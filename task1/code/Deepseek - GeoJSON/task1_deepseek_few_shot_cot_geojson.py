#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os, re, time, warnings, json, random, traceback
warnings.filterwarnings("ignore")

# ----------------- Imports ----------------
print("=" * 80)
print("STEP 1: Importing libraries...")
print("=" * 80)
try:
    import pandas as pd
    import numpy as np
    import geopandas as gpd  
    import shapely
    import shapely.wkt
    import shapely.errors
    print("✅ Standard libraries imported successfully")
except Exception as e:
    print(f"❌ Error importing standard libraries: {e}")
    traceback.print_exc()
    exit(1)

try:
    from langchain_ollama import ChatOllama
    from langchain_core.messages import HumanMessage, SystemMessage, AIMessage
    from langchain_core.prompts import PromptTemplate
    print("✅ LangChain libraries imported successfully")
except Exception as e:
    print(f"❌ Error importing LangChain libraries: {e}")
    traceback.print_exc()
    exit(1)

# ----------------- Config -----------------
print("\n" + "=" * 80)
print("STEP 2: Configuration")
print("=" * 80)
MODEL = "deepseek-r1:14b"
MODEL_ABBR = "deepseek_14b"
RANDOM_SEED = 42
random.seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)
print(f"✅ Model: {MODEL}")
print(f"✅ Random seed: {RANDOM_SEED}")

# ----------------- Paths ------------------
print("\n" + "=" * 80)
print("STEP 3: Setting up paths")
print("=" * 80)
BASE_DIR = os.path.dirname(__file__) if "__file__" in globals() else os.getcwd()

def first_existing(*paths):
    for p in paths:
        if os.path.exists(p):
            return os.path.abspath(p)
    return None

DATA_DIR = first_existing(
    os.path.join(BASE_DIR, "../../..", "dataset", "input"),
    os.path.join(BASE_DIR, "dataset", "input"),
)
if not DATA_DIR:
    print("❌ Could not locate dataset/input")
    raise FileNotFoundError("Could not locate dataset/input")

OUT_DIR = os.path.join(BASE_DIR, "dataset", "result", "temp_geojson")
os.makedirs(OUT_DIR, exist_ok=True)

CSV_PATH = os.path.join(OUT_DIR, f"task1_{MODEL_ABBR}_few_shot_cot_geojson.csv")
LOG_PATH = os.path.join(OUT_DIR, f"task1_{MODEL_ABBR}_few_shot_cot_geojson.txt")

print(f"✅ BASE_DIR: {os.path.abspath(BASE_DIR)}")
print(f"✅ DATA_DIR: {DATA_DIR}")
print(f"✅ OUT_DIR:  {os.path.abspath(OUT_DIR)}")

# ----------------- Helper Function ------------------
print("\n" + "=" * 80)
print("STEP 4: Defining helper functions")
print("=" * 80)

def wkt_to_geojson_string(wkt_str: str) -> str | None:
    """Converts a WKT string into a GeoJSON string."""
    if not wkt_str or pd.isna(wkt_str):
        return None
    try:
        geom = shapely.wkt.loads(wkt_str)
        return shapely.to_geojson(geom)
    except shapely.errors.WKTReadingError:
        print(f"⚠️  Warning: Could not parse WKT: {wkt_str[:50]}...")
        return None
    except Exception as e:
        print(f"⚠️  Warning: Unexpected error in WKT conversion: {e}")
        return None

print("✅ Helper functions defined")

# ----------------- Load Data --------------
print("\n" + "=" * 80)
print("STEP 5: Loading data")
print("=" * 80)
objects_path = os.path.join(DATA_DIR, "Copy of objects_embeddings.csv")
relations_path = os.path.join(DATA_DIR, "Copy of relations.csv")

if not os.path.isfile(objects_path):
    print(f"❌ Missing: {objects_path}")
    raise FileNotFoundError(f"Missing: {objects_path}")
if not os.path.isfile(relations_path):
    print(f"❌ Missing: {relations_path}")
    raise FileNotFoundError(f"Missing: {relations_path}")

print(f"✅ Found objects file: {objects_path}")
print(f"✅ Found relations file: {relations_path}")

try:
    objects = pd.read_csv(
        objects_path,
        usecols=["objectid", "geometry", "source", "geom_type", "n_tokens"]
    )
    print(f"✅ Loaded {len(objects)} objects")
    print(f"   Columns: {objects.columns.tolist()}")
except Exception as e:
    print(f"❌ Error loading objects: {e}")
    traceback.print_exc()
    exit(1)

try:
    relations = pd.read_csv(relations_path)
    print(f"✅ Loaded {len(relations)} relations")
    print(f"   Columns: {relations.columns.tolist()}")
except Exception as e:
    print(f"❌ Error loading relations: {e}")
    traceback.print_exc()
    exit(1)

# ----------------- Clean & Merge ----------
print("\n" + "=" * 80)
print("STEP 6: Cleaning and merging data")
print("=" * 80)

drop_cols = [
    "geometry_subject", "source_subject", "geom_type_subject", "n_tokens_subject",
    "geometry", "source", "geom_type", "n_tokens"
]
relations = relations.drop(columns=[c for c in drop_cols if c in relations.columns], errors="ignore")
print(f"✅ Dropped existing duplicate columns")

for col in ["subjectid", "objectid"]:
    if col not in relations.columns:
        print(f"❌ Column '{col}' missing in relations.csv")
        raise KeyError(f"Column '{col}' missing in relations.csv")

objects_subj = objects.rename(columns={
    "objectid": "subjectid",
    "geometry": "geometry_subject",
    "source":   "source_subject",
    "geom_type":"geom_type_subject",
    "n_tokens": "n_tokens_subject"
})

try:
    relations = relations.merge(
        objects_subj[["subjectid","geometry_subject","source_subject","geom_type_subject","n_tokens_subject"]],
        on="subjectid", how="inner"
    )
    print(f"✅ Merged subject geometries: {len(relations)} rows")
except Exception as e:
    print(f"❌ Error merging subject data: {e}")
    traceback.print_exc()
    exit(1)

try:
    relations = relations.merge(
        objects[["objectid","geometry","source","geom_type","n_tokens"]],
        on="objectid", how="inner"
    )
    print(f"✅ Merged object geometries: {len(relations)} rows")
except Exception as e:
    print(f"❌ Error merging object data: {e}")
    traceback.print_exc()
    exit(1)

def _coalesce(df, out, cands):
    for c in cands:
        if c in df.columns:
            df[out] = df[c]
            return

_coalesce(relations, "geometry_subject", ["geometry_subject","geometry_subject_x","geometry_subject_y"])
_coalesce(relations, "geom_type_subject", ["geom_type_subject","geom_type_subject_x","geom_type_subject_y"])
_coalesce(relations, "geometry", ["geometry","geometry_x","geometry_y"])
_coalesce(relations, "geom_type", ["geom_type","geom_type_x","geom_type_y"])
_coalesce(relations, "source_subject", ["source_subject","source_subject_x","source_subject_y"])
_coalesce(relations, "source", ["source","source_x","source_y"])
_coalesce(relations, "n_tokens_subject", ["n_tokens_subject","n_tokens_subject_x","n_tokens_subject_y"])
_coalesce(relations, "n_tokens", ["n_tokens","n_tokens_x","n_tokens_y"])

relations.drop(columns=[c for c in relations.columns if c.endswith("_x") or c.endswith("_y")],
               inplace=True, errors="ignore")
print(f"✅ Cleaned duplicate columns")
print(f"   Final columns: {relations.columns.tolist()}")

# ----------------- Convert WKT to GeoJSON -----------------
print("\n" + "=" * 80)
print("STEP 7: Converting WKT to GeoJSON")
print("=" * 80)

try:
    print("Converting geometry_subject...")
    relations["geojson_subject"] = relations["geometry_subject"].apply(wkt_to_geojson_string)
    null_count_subject = relations["geojson_subject"].isna().sum()
    print(f"   Converted, {null_count_subject} null values")
    
    print("Converting geometry...")
    relations["geojson"] = relations["geometry"].apply(wkt_to_geojson_string)
    null_count_object = relations["geojson"].isna().sum()
    print(f"   Converted, {null_count_object} null values")
    
    initial_count = len(relations)
    relations.dropna(subset=["geojson_subject", "geojson"], inplace=True)
    dropped_count = initial_count - len(relations)
    
    if dropped_count > 0:
        print(f"⚠️  Dropped {dropped_count} rows due to invalid WKT geometries")
    print(f"✅ Conversion complete: {len(relations)} valid samples remaining")
except Exception as e:
    print(f"❌ Error during WKT to GeoJSON conversion: {e}")
    traceback.print_exc()
    exit(1)

# ----------------- Relation Map -----------
print("\n" + "=" * 80)
print("STEP 8: Creating relation map")
print("=" * 80)

required_for_map = ["geom_type_subject", "predicate", "geom_type"]
missing = [c for c in required_for_map if c not in relations.columns]
if missing:
    print(f"❌ Missing columns: {missing}")
    raise KeyError(f"Missing columns after merge: {missing}")

relate_df = (
    relations[["geom_type_subject", "predicate", "geom_type"]]
    .drop_duplicates()
    .reset_index(drop=True)
)
relate_df["rid"] = relate_df.index
relate_df["output"] = "(" + relate_df["geom_type_subject"] + "," + relate_df["predicate"] + "," + relate_df["geom_type"] + ")"

relations = relations.merge(
    relate_df, on=["geom_type_subject", "predicate", "geom_type"], how="left"
)
print(f"✅ Created {len(relate_df)} unique relation types")

if "idx" not in relations.columns:
    print("❌ Column 'idx' is missing")
    raise KeyError("Column 'idx' is missing in relations; required for splits.")

# Create splits
relations_example = relations[relations["idx"] >= 200].reset_index(drop=True)
relations_train = relations[(relations["idx"] >= 40) & (relations["idx"] < 200)].reset_index(drop=True)
print(f"✅ Created example set: {len(relations_example)} samples")
print(f"✅ Created training set: {len(relations_train)} samples")

# ----------------- Get Already Processed Samples -----------------
print("\n" + "=" * 80)
print("STEP 9: Checking for already processed samples")
print("=" * 80)

def get_processed_idx_from_log(path: str) -> set:
    """Extract all 'idx' values that have been processed from the log file."""
    processed_idx = set()
    if not os.path.isfile(path) or os.path.getsize(path) == 0:
        return processed_idx
    
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
                if "idx" in rec and isinstance(rec["idx"], int):
                    processed_idx.add(rec["idx"])
            except Exception:
                continue
    return processed_idx

processed_idx = get_processed_idx_from_log(LOG_PATH)
print(f"✅ Found {len(processed_idx)} already processed samples")
if len(processed_idx) > 0:
    print(f"   Sample indices: {sorted(list(processed_idx))[:10]}{'...' if len(processed_idx) > 10 else ''}")

# ----------------- Select Test Samples -----------------
print("\n" + "=" * 80)
print("STEP 10: Selecting test samples")
print("=" * 80)

TARGET_SAMPLES = 400 
all_test_samples = relations.copy()
print(f"✅ Total samples available: {len(all_test_samples)}")

unprocessed_samples = all_test_samples[~all_test_samples["idx"].isin(processed_idx)].copy()
print(f"✅ Already processed: {len(processed_idx)} samples")
print(f"✅ Unprocessed remaining: {len(unprocessed_samples)} samples")

samples_needed = TARGET_SAMPLES - len(processed_idx)
print(f"✅ Samples needed to reach {TARGET_SAMPLES}: {samples_needed}")

if samples_needed <= 0:
    print(f"✅ Already have {TARGET_SAMPLES} or more processed samples!")
    relations_test = pd.DataFrame()
elif len(unprocessed_samples) >= samples_needed:
    relations_test = unprocessed_samples.sample(n=samples_needed, random_state=RANDOM_SEED).reset_index(drop=True)
    print(f"✅ Randomly selected {samples_needed} new samples")
    print(f"   Selected indices: {relations_test['idx'].tolist()}")
elif len(unprocessed_samples) > 0:
    relations_test = unprocessed_samples.reset_index(drop=True)
    print(f"⚠️  Only {len(unprocessed_samples)} unprocessed samples available")
else:
    print("⚠️  No unprocessed samples available!")
    relations_test = pd.DataFrame()

selected_indices_path = None
if len(relations_test) > 0:
    selected_indices_path = os.path.join(OUT_DIR, f"selected_indices_{MODEL_ABBR}_few_shot_batch_geojson.json")
    with open(selected_indices_path, 'w') as f:
        json.dump({
            "random_seed": RANDOM_SEED,
            "selected_indices": relations_test["idx"].tolist(),
            "count": len(relations_test),
            "previously_processed": len(processed_idx),
            "total_after_this_run": len(processed_idx) + len(relations_test),
            "total_available": len(all_test_samples)
        }, f, indent=2)
    print(f"✅ Selected indices saved to: {selected_indices_path}")

# ----------------- Few-Shot Prompt Setup (FIXED) -----------------
print("\n" + "=" * 80)
print("STEP 11: Setting up prompts")
print("=" * 80)

SYSTEM_PROMPT_FEW_SHOT = """You will be given the GeoJSON format of geometries given the subject A and reference object B.
Classify their spatial relations into one of the following predicates: contains, within, touches, equals, crosses, disjoint, overlaps.
The predicates are defined by DE-9IM and Open Geospatial Consortium. If A equals to B, there is no need to return 'within' or 'contains'.

- MAKE SURE the rationale is complete, professional, consistent, coherent, and accurate to derive the answer for the classification task.
- MAKE SURE the output ends with the 'ANSWER: (Geometry Type A, PREDICATE, Geometry Type B)', where the PREDICATE is one of the seven predicates stated,
and the Geometry Types are Point, LineString, Polygon.
- MAKE SURE the PREDICATE satisfies the dimension requirements defined by DE-9IM and OGC given Geometry Type A and Geometry Type B.
- MAKE SURE the same decision process as shown in the examples is used to reason about the answer.
- DO NOT ask repeated questions.
"""

def get_cot_example(row):
    """Build reasoning + answer string for each example."""
    return (
        f"Geometry A: {row['geojson_subject']}\n"
        f"Geometry B: {row['geojson']}\n"
        f"Rationale: The reasoning follows DE-9IM logic for {row['geom_type_subject']} and {row['geom_type']}.\n"
        f"ANSWER: ({row['geom_type_subject']}, {row['predicate']}, {row['geom_type']})"
    )

def get_examples(row, num_examples=3):
    """Get relevant examples based on geometry types."""
    geom_type_subject = row["geom_type_subject"]
    geom_type = row["geom_type"]
    df = relations_example[
        (relations_example["geom_type_subject"] == geom_type_subject)
        & (relations_example["geom_type"] == geom_type)
    ]
    if df.empty:
        df = relations_example.sample(min(num_examples, len(relations_example)), replace=True, random_state=RANDOM_SEED)
    else:
        df = df.sample(min(num_examples, len(df)), replace=False, random_state=RANDOM_SEED)
    
    examples_text = "\n\n[EXAMPLES]\n"
    for idx, ex_row in df.iterrows():
        examples_text += get_cot_example(ex_row) + "\n\n"
    examples_text += "[END EXAMPLES]\n"
    return examples_text

print("✅ Prompt templates configured")

# ----------------- LLM Setup -----------------
print("\n" + "=" * 80)
print("STEP 12: Setting up LLM connection")
print("=" * 80)

try:
    llm = ChatOllama(
        model=MODEL, 
        temperature=0.2,
        base_url="http://ollama.apps.crdig.ulaval.ca"
    )
    print(f"✅ LLM initialized: {MODEL}")
    print(f"   Base URL: http://ollama.apps.crdig.ulaval.ca")
except Exception as e:
    print(f"❌ Error initializing LLM: {e}")
    traceback.print_exc()
    exit(1)

# Test connection
print("\n" + "=" * 80)
print("STEP 13: Testing LLM connection")
print("=" * 80)
try:
    print("Sending test message...")
    test_response = llm.invoke([HumanMessage(content="Reply with exactly: TEST OK")])
    print(f"✅ Connection successful!")
    print(f"   Response: {test_response.content[:100]}")
except Exception as e:
    print(f"❌ Connection test failed: {e}")
    print("   Full error:")
    traceback.print_exc()
    print("\n⚠️  Continuing anyway, but expect errors during inference...")

def call_llm_few_shot(geojson_a: str, geojson_b: str, row) -> str:
    """Call LLM with few-shot prompt using string concatenation instead of format()."""
    # Get examples
    examples_text = get_examples(row, num_examples=3)
    
    # Build the full prompt by concatenating strings (avoids format() issues with JSON)
    full_prompt = (
        SYSTEM_PROMPT_FEW_SHOT + "\n" +
        examples_text + "\n" +
        f"Geometry A: {geojson_a}\n" +
        f"Geometry B: {geojson_b}\n" +
        "Desired output:"
    )
    
    print(f"      Prompt length: {len(full_prompt)} chars")
    
    messages = [HumanMessage(content=full_prompt)]
    resp = llm.invoke(messages)
    return getattr(resp, "content", resp)

# Load existing predictions
if os.path.isfile(CSV_PATH):
    preds = pd.read_csv(CSV_PATH).to_dict("records")
    print(f"✅ Loaded {len(preds)} existing predictions")
else:
    preds = []
    print("✅ Starting fresh (no existing predictions)")

# Regex for predicate extraction
predicates = ["contains", "within", "touches", "equals", "crosses", "disjoint", "overlaps"]
pattern = re.compile(r"\b(" + "|".join(map(re.escape, predicates)) + r")\b", flags=re.IGNORECASE)

def extract_answer(text: str) -> str:
    """Extract the ANSWER: section from model output."""
    t = (text or "").strip()
    
    if "ANSWER:" in t.upper():
        try:
            answer_part = re.split(r'ANSWER\s*:', t, flags=re.IGNORECASE)[-1].strip()
            match = re.search(r'\(([^,]+),\s*(' + '|'.join(predicates) + r')\s*,\s*([^)]+)\)', 
                            answer_part, flags=re.IGNORECASE)
            if match:
                return f"<answer>({match.group(1).strip()},{match.group(2).lower()},{match.group(3).strip()})</answer>"
        except Exception:
            pass
    
    match = re.search(r'\(([^,]+),\s*(' + '|'.join(predicates) + r')\s*,\s*([^)]+)\)', 
                     t, flags=re.IGNORECASE)
    if match:
        return f"<answer>({match.group(1).strip()},{match.group(2).lower()},{match.group(3).strip()})</answer>"
    
    if pattern.search(t):
        pred = pattern.search(t).group(1).lower()
        return f"<answer>(Unknown, {pred}, Unknown)</answer>"
    
    return "<answer>(Unknown, disjoint, Unknown)</answer>"

# ----------------- Inference Loop ---------
print("\n" + "=" * 80)
print("STEP 14: Running inference")
print("=" * 80)

if len(relations_test) == 0:
    print("⚠️  No samples to process. Exiting.")
    exit(0)

print(f"Processing {len(relations_test)} samples...")
print("=" * 80)

log_f = open(LOG_PATH, "a", encoding="utf-8")

try:
    for idx, row in relations_test.iterrows():
        if int(row["idx"]) in processed_idx:
            print(f"⏭️  Skipping sample {idx} (idx={int(row['idx'])}) - already processed")
            continue

        print(f"\n📍 Processing sample {idx + 1}/{len(relations_test)} (idx={int(row['idx'])})")
        print(f"   Subject: {row['geom_type_subject']} | Object: {row['geom_type']}")
        print(f"   Actual predicate: {row['predicate']}")
        
        t0 = time.perf_counter()
        try:
            print(f"   🔄 Calling LLM...")
            pred_raw = call_llm_few_shot(row["geojson_subject"], row["geojson"], row)
            pred_text = extract_answer(pred_raw)
            ok = True
            err_msg = ""
            print(f"   ✅ LLM responded ({len(pred_raw)} chars)")
        except Exception as e:
            pred_raw = ""
            pred_text = f"<answer>(Unknown, disjoint, Unknown)</answer>"
            ok = False
            err_msg = repr(e)
            print(f"   ❌ LLM call failed: {err_msg}")
            traceback.print_exc()
        
        dt = time.perf_counter() - t0

        rec = {
            "idx": int(row["idx"]),
            "objectid": row["objectid"],
            "subjectid": row["subjectid"],
            "geom_type_subject": row["geom_type_subject"],
            "predicate_actual": row["predicate"],
            "geom_type": row["geom_type"],
            "prediction": pred_text,
            "raw": pred_raw,
            "elapsed_sec": round(dt, 4),
            "model": MODEL,
            "mode": "few_shot_geojson",
            "sample_index": idx
        }

        log_f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        log_f.flush()

        preds.append({
            "idx": int(row["idx"]),
            "sample_index": idx,
            "objectid": row["objectid"],
            "subjectid": row["subjectid"],
            "output": pred_text,
            "text": pred_raw,
            "elapsed_sec": dt
        })

        actual_tuple = f"({row['geom_type_subject']},{row['predicate']},{row['geom_type']})"
        status = "✅" if ok else "❌"
        print(f"   {status} Time: {dt:.3f}s | Predicted: {pred_text}")
        print(f"   Expected: {actual_tuple}")

        if (idx + 1) % 50 == 0:
            pd.DataFrame(preds).to_csv(CSV_PATH, index=False)
            print(f"\n💾 Progress saved: {idx+1} predictions to {CSV_PATH}")

finally:
    log_f.close()

pd.DataFrame(preds).to_csv(CSV_PATH, index=False)

print("\n" + "=" * 80)
print("STEP 15: Complete!")
print("=" * 80)
print(f"✅ Saved {len(preds)} predictions")
print(f"   📄 JSONL log: {LOG_PATH}")
print(f"   📊 CSV file: {CSV_PATH}")
if selected_indices_path:
    print(f"   📋 Indices: {selected_indices_path}")
print("=" * 80)