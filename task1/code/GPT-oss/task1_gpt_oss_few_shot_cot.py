#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os, re, time, warnings, json, random
warnings.filterwarnings("ignore")
# ----------------- Imports ----------------
import pandas as pd
import numpy as np
import geopandas as gpd  
import shapely           

# For this:
from langchain_ollama import ChatOllama
from langchain.schema import HumanMessage, SystemMessage, AIMessage
from langchain.prompts import ChatPromptTemplate, PromptTemplate, FewShotPromptTemplate

# ----------------- Config -----------------
MODEL = "gpt-oss" 
MODEL_ABBR = "gpt_oss"

# Set random seed for reproducibility
RANDOM_SEED = 42
random.seed(RANDOM_SEED)

# ----------------- Paths ------------------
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
    raise FileNotFoundError("Could not locate dataset/input. Tried ../dataset/input and ./dataset/input")

OUT_DIR = os.path.join(BASE_DIR, "dataset", "result", "temp")
os.makedirs(OUT_DIR, exist_ok=True)

CSV_PATH = os.path.join(OUT_DIR, f"task1_{MODEL_ABBR}_few_shot_cot.csv")
LOG_PATH = os.path.join(OUT_DIR, f"task1_{MODEL_ABBR}_few_shot_cot.txt") 

print("BASE_DIR :", os.path.abspath(BASE_DIR))
print("DATA_DIR :", DATA_DIR)
print("OUT_DIR  :", os.path.abspath(OUT_DIR))
print(f"RANDOM_SEED: {RANDOM_SEED}")

# ----------------- Load Data --------------
objects_path   = os.path.join(DATA_DIR, "Copy of objects_embeddings.csv")
relations_path = os.path.join(DATA_DIR, "Copy of relations.csv")
if not os.path.isfile(objects_path):
    raise FileNotFoundError(f"Missing: {objects_path}")
if not os.path.isfile(relations_path):
    raise FileNotFoundError(f"Missing: {relations_path}")

objects = pd.read_csv(
    objects_path,
    usecols=["objectid", "geometry", "source", "geom_type", "n_tokens"]
)
print("Columns of objects:", objects.columns.tolist())

relations = pd.read_csv(relations_path)
print("Columns of relations (raw):", relations.columns.tolist())

# ----------------- Clean & Merge ----------
drop_cols = [
    "geometry_subject", "source_subject", "geom_type_subject", "n_tokens_subject",
    "geometry", "source", "geom_type", "n_tokens"
]
relations = relations.drop(columns=[c for c in drop_cols if c in relations.columns], errors="ignore")

for col in ["subjectid", "objectid"]:
    if col not in relations.columns:
        raise KeyError(f"Column '{col}' missing in relations.csv")

objects_subj = objects.rename(columns={
    "objectid": "subjectid",
    "geometry": "geometry_subject",
    "source":   "source_subject",
    "geom_type":"geom_type_subject",
    "n_tokens": "n_tokens_subject"
})
relations = relations.merge(
    objects_subj[["subjectid","geometry_subject","source_subject","geom_type_subject","n_tokens_subject"]],
    on="subjectid", how="inner"
)

relations = relations.merge(
    objects[["objectid","geometry","source","geom_type","n_tokens"]],
    on="objectid", how="inner"
)

def _coalesce(df, out, cands):
    for c in cands:
        if c in df.columns:
            df[out] = df[c]
            return

_coalesce(relations, "geometry_subject", ["geometry_subject","geometry_subject_x","geometry_subject_y"])
_coalesce(relations, "geom_type_subject", ["geom_type_subject","geom_type_subject_x","geom_type_subject_y"])
_coalesce(relations, "geometry",        ["geometry","geometry_x","geometry_y"])
_coalesce(relations, "geom_type",       ["geom_type","geom_type_x","geom_type_y"])
_coalesce(relations, "source_subject",  ["source_subject","source_subject_x","source_subject_y"])
_coalesce(relations, "source",          ["source","source_x","source_y"])
_coalesce(relations, "n_tokens_subject",["n_tokens_subject","n_tokens_subject_x","n_tokens_subject_y"])
_coalesce(relations, "n_tokens",        ["n_tokens","n_tokens_x","n_tokens_y"])

relations.drop(columns=[c for c in relations.columns if c.endswith("_x") or c.endswith("_y")],
               inplace=True, errors="ignore")

print("Columns of relations (clean):", relations.columns.tolist())

# ----------------- Relation Map -----------
required_for_map = ["geom_type_subject", "predicate", "geom_type"]
missing = [c for c in required_for_map if c not in relations.columns]
if missing:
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

if "idx" not in relations.columns:
    raise KeyError("Column 'idx' is missing in relations; required for splits.")

relations_example = relations[relations["idx"] >= 200].reset_index(drop=True)
relations_test    = relations[relations["idx"] < 40].reset_index(drop=True)
relations_train   = relations[(relations["idx"] >= 40) & (relations["idx"] < 200)].reset_index(drop=True)

# ----------------- GET ALREADY PROCESSED IDX FROM TXT -----------------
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
print(f"Found {len(processed_idx)} already processed samples: {sorted(processed_idx)[:10]}..." if len(processed_idx) > 10 else sorted(processed_idx))

# ----------------- SELECT UNPROCESSED SAMPLES (NEED 400 TOTAL) -----------------
all_test_samples = relations.copy()
print(f"Total samples available in dataset: {len(all_test_samples)}")

unprocessed_samples = all_test_samples[~all_test_samples["idx"].isin(processed_idx)].copy()
print(f"Already processed: {len(processed_idx)} samples")
print(f"Unprocessed samples remaining: {len(unprocessed_samples)}")

samples_needed = 400 - len(processed_idx)
print(f"Samples needed to reach 400 total: {samples_needed}")

if samples_needed <= 0:
    print("✅ Already have 400 or more processed samples!")
    relations_test = pd.DataFrame()
elif len(unprocessed_samples) >= samples_needed:
    relations_test = unprocessed_samples.sample(n=samples_needed, random_state=RANDOM_SEED).reset_index(drop=True)
    print(f"Randomly selected {samples_needed} new samples to reach 400 total")
elif len(unprocessed_samples) > 0:
    relations_test = unprocessed_samples.reset_index(drop=True)
    print(f"Warning: Only {len(unprocessed_samples)} unprocessed samples available")
    print(f"Will have {len(processed_idx) + len(unprocessed_samples)} total samples (less than 400)")
else:
    print("No unprocessed samples available!")
    relations_test = pd.DataFrame()

if len(relations_test) > 0:
    selected_indices_path = os.path.join(OUT_DIR, f"selected_indices_{MODEL_ABBR}_few_shot_batch.json")
    with open(selected_indices_path, 'w') as f:
        json.dump({
            "random_seed": RANDOM_SEED,
            "selected_indices": relations_test["idx"].tolist(),
            "count": len(relations_test),
            "previously_processed": len(processed_idx),
            "total_after_this_run": len(processed_idx) + len(relations_test),
            "total_available": len(all_test_samples)
        }, f, indent=2)
    print(f"Selected indices saved to: {selected_indices_path}")

# ----------------- Few-Shot Prompt -----------------
SYSTEM_PROMPT_FEW_SHOT = """You will be given the WKT format of geometries given the subject A and reference object B.
Classify their spatial relations into one of the following predicates: contains, within, touches, equals, crosses, disjoint, overlaps.
The predicates are defined by DE-9IM and Open Geospatial Consortium. If A equals to B, there is no need to return 'within' or 'contains'.

- MAKE SURE the rationale is complete, professional, consistent, coherent, and accurate to derive the answer for the classification task.
- MAKE SURE the output ends with the 'ANSWER: (Geometry Type A, PREDICATE, Geometry Type B)', where the PREDICATE is one of the seven predicates stated,
and the Geometry Types are Point, LineString, Polygon.
- MAKE SURE the PREDICATE satisfies the dimension requirements defined by DE-9IM and OGC given Geometry Type A and Geometry Type B.
- MAKE SURE the same decision process as shown in the examples is used to reason about the answer.
- DO NOT ask repeated questions.

[EXAMPLES]
"""

def get_cot_example(row):
    """Build reasoning + answer string for each example."""
    return (
        f"Geometry A: {row['geometry_subject']}\n"
        f"Geometry B: {row['geometry']}\n"
        f"Rationale: The reasoning follows DE-9IM logic for {row['geom_type_subject']} and {row['geom_type']}.\n"
        f"ANSWER: ({row['geom_type_subject']}, {row['predicate']}, {row['geom_type']})"
    )

def get_examples(row):
    """Get relevant examples based on geometry types."""
    geom_type_subject = row["geom_type_subject"]
    geom_type = row["geom_type"]
    df = relations_example[
        (relations_example["geom_type_subject"] == geom_type_subject)
        & (relations_example["geom_type"] == geom_type)
    ]
    if df.empty:
        df = relations_example.sample(min(5, len(relations_example)), replace=True, random_state=RANDOM_SEED)
    df = df.copy()
    df["example"] = df.apply(lambda r: get_cot_example(r), axis=1)
    examples = (
        df[["geometry_subject", "geometry", "example"]]
        .head(min(5, len(df)))
        .rename(
            columns={
                "geometry_subject": "WKT_A",
                "geometry": "WKT_B",
                "example": "Relation",
            }
        )
        .to_dict("records")
    )
    return examples

example_prompt = PromptTemplate(
    input_variables=["WKT_A", "WKT_B", "Relation"],
    template="Geometry A: {WKT_A}\nGeometry B: {WKT_B}\nDesired output: {Relation}",
)

# ----------------- LLM Setup -----------------
# Connect to university Ollama server
llm = ChatOllama(
    model=MODEL, 
    temperature=0.2,
    base_url="http://ollama.apps.crdig.ulaval.ca"
)

def call_llm_few_shot(wkt_a: str, wkt_b: str, row) -> str:
    """Call LLM with few-shot prompt."""
    # Get relevant examples for this geometry pair
    examples = get_examples(row)
    
    # Create a new few-shot prompt with these examples
    dynamic_prompt = FewShotPromptTemplate(
        examples=examples,
        example_prompt=example_prompt,
        prefix=SYSTEM_PROMPT_FEW_SHOT,
        suffix="\n[END EXAMPLES]\n\nGeometry A: {WKT_A}\nGeometry B: {WKT_B}\nDesired output:",
        input_variables=["WKT_A", "WKT_B"],
    )
    
    # Format the prompt
    formatted_prompt = dynamic_prompt.format(WKT_A=wkt_a, WKT_B=wkt_b)
    
    print(f'--- Few-shot prompt length: {len(formatted_prompt)} chars ---')
    
    # Create message and invoke
    messages = [HumanMessage(content=formatted_prompt)]
    resp = llm.invoke(messages)
    return getattr(resp, "content", resp)

if os.path.isfile(CSV_PATH):
    preds = pd.read_csv(CSV_PATH).to_dict("records")
else:
    preds = []

# Regex for predicate sanity check
predicates = ["contains", "within", "touches", "equals", "crosses", "disjoint", "overlaps"]
pattern = re.compile(r"\b(" + "|".join(map(re.escape, predicates)) + r")\b", flags=re.IGNORECASE)

def extract_answer(text: str) -> str:
    """Extract the ANSWER: section from model output."""
    t = (text or "").strip()
    
    # Look for "ANSWER:" pattern
    if "ANSWER:" in t.upper():
        try:
            # Extract everything after ANSWER:
            answer_part = re.split(r'ANSWER\s*:', t, flags=re.IGNORECASE)[-1].strip()
            # Try to find the tuple pattern
            match = re.search(r'\(([^,]+),\s*(' + '|'.join(predicates) + r')\s*,\s*([^)]+)\)', 
                            answer_part, flags=re.IGNORECASE)
            if match:
                return f"<answer>({match.group(1).strip()},{match.group(2).lower()},{match.group(3).strip()})</answer>"
        except Exception:
            pass
    
    # Fallback: look for tuple pattern anywhere in text
    match = re.search(r'\(([^,]+),\s*(' + '|'.join(predicates) + r')\s*,\s*([^)]+)\)', 
                     t, flags=re.IGNORECASE)
    if match:
        return f"<answer>({match.group(1).strip()},{match.group(2).lower()},{match.group(3).strip()})</answer>"
    
    # Last resort: try to find any predicate
    if pattern.search(t):
        pred = pattern.search(t).group(1).lower()
        return f"<answer>(Unknown, {pred}, Unknown)</answer>"
    
    return "<answer>(Unknown, disjoint, Unknown)</answer>"

# ----------------- Inference Loop ---------
if len(relations_test) == 0:
    print("No samples to process. Exiting.")
    exit(0)

log_f = open(LOG_PATH, "a", encoding="utf-8")

try:
    for idx, row in relations_test.iterrows():
        if int(row["idx"]) in processed_idx:
            print(f"Skipping sample {idx} (orig idx {int(row['idx'])}) - already processed")
            continue

        t0 = time.perf_counter()
        try:
            pred_raw = call_llm_few_shot(row["geometry_subject"], row["geometry"], row)
            pred_text = extract_answer(pred_raw)
            ok = True
            err_msg = ""
        except Exception as e:
            pred_raw = ""
            pred_text = f"<answer>(Unknown, disjoint, Unknown)</answer>"
            ok = False
            err_msg = repr(e)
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
            "mode": "few_shot",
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
        print(f"sample {idx:>3} (orig idx {int(row['idx']):>4}) | {('OK' if ok else 'ERR'):>3} | {dt:6.3f}s | pred: {pred_text} | actual: {actual_tuple}")
        if not ok:
            print("   ↳ error:", err_msg)

        if (idx + 1) % 50 == 0:
            pd.DataFrame(preds).to_csv(CSV_PATH, index=False)
            print("---- progress ----")
            print(f"saved {idx+1} predictions to {CSV_PATH}")

finally:
    log_f.close()

pd.DataFrame(preds).to_csv(CSV_PATH, index=False)
print(f"✅ Done. Saved {len(preds)} predictions to:\n- TXT (JSONL): {LOG_PATH}\n- CSV        : {CSV_PATH}\n- INDICES    : {selected_indices_path if len(relations_test) > 0 else 'N/A'}")