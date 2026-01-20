#!/usr/bin/env python3
# -*- coding: utf-8 -*-
 
import os, re, time, warnings, json
warnings.filterwarnings("ignore")

# ----------------- Config -----------------
MODEL = "deepseek-r1:14b"
MODEL_ABBR = "deepseek_14b"

# ----------------- Paths ------------------
BASE_DIR = os.path.dirname(__file__) if "__file__" in globals() else os.getcwd()

def first_existing(*paths):
    for p in paths:
        if os.path.exists(p):
            return os.path.abspath(p)
    return None

# Your data lives in ../dataset/input (per your tree)
DATA_DIR = first_existing(
    os.path.join(BASE_DIR, "..", "dataset", "input"),
    os.path.join(BASE_DIR, "dataset", "input"),
)
if not DATA_DIR:
    raise FileNotFoundError("Could not locate dataset/input. Tried ../dataset/input and ./dataset/input")

# Keep results under task1/dataset/result/temp
OUT_DIR = os.path.join(BASE_DIR, "dataset", "result", "temp")
os.makedirs(OUT_DIR, exist_ok=True)

prompt_mode = 'few_shot'
CSV_PATH = os.path.join(OUT_DIR, f"task1_{MODEL_ABBR}_{prompt_mode}_original_prompt.csv")
LOG_PATH = os.path.join(OUT_DIR, f"task1_{MODEL_ABBR}_{prompt_mode}_original_prompt.txt")  

print("BASE_DIR :", os.path.abspath(BASE_DIR))
print("DATA_DIR :", DATA_DIR)
print("OUT_DIR  :", os.path.abspath(OUT_DIR))

# ----------------- Imports ----------------
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt  
import geopandas as gpd          
import shapely                   

from langchain_ollama import ChatOllama
from langchain_core.prompts import ChatPromptTemplate
from langchain.prompts.prompt import PromptTemplate
from langchain.prompts.few_shot import FewShotPromptTemplate
from langchain.chains import LLMChain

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

# ----------------- FEW-SHOT PROMPT SETUP -----------------
prefix = """
You will be given the WKT format of geometries given the subject A and reference object B.
Classify their spatial relations into one of the following predicates: contains, within, touches, equals, crosses, disjoint, overlaps.
The predicates are defined by DE-9IM and Open Geospatial Consortium. If A equals to B, there is no need to return 'within' or 'contains'.

- Return in the format (Geometry type A, PREDICATE, geometry type B), and nothing else. Geometry types are Point, LineString, Polygon.
- MAKE SURE the PREDICATE in your output is one of the seven predicates stated.
- MAKE SURE the PREDICATE satisfies the the dimension requirements defined by DE-9IM and OGC given Geometry Type A and Geometry Type B.
- TRY YOUR BEST to understand how the spatial relations in the examples are determined.


[EXAMPLES]
"""

suffix = """
[END EXAMPLES]

Geometry A: {WKT_A}
Geometry B: {WKT_B}
Desired output:
"""

def get_examples(row):
    np.random.seed()
    geom_type_subject = row['geom_type_subject']
    geom_type = row['geom_type']
    # create the example set
    df = relations_example[(relations_example['geom_type_subject']==geom_type_subject) &
                            (relations_example['geom_type']==geom_type)]
    examples = (df[['geometry_subject', 'geometry', 'output']].sample(5).rename(
        columns={'geometry_subject': 'WKT_A',
                  'geometry': 'WKT_B',
                  'output': 'Relation'}).to_dict('records')
    )
    return examples

example_prompt = PromptTemplate(
    input_variables=["WKT_A", "WKT_B", 'Relation'],
    template="Geometry A: {WKT_A}\nGeometry B: {WKT_B}\nDesired output: {Relation}"
)

# ----------------- LLM Setup --------------
llm = ChatOllama(model=MODEL, temperature=0.2)

# ----------------- Resume from TXT --------
def get_last_idx_from_log(path: str) -> int:
    """Return last processed idx from JSONL log; -1 if none."""
    if not os.path.isfile(path) or os.path.getsize(path) == 0:
        return -1
    last_idx = -1
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
                if "idx" in rec and isinstance(rec["idx"], int):
                    last_idx = max(last_idx, rec["idx"])
            except Exception:
                continue
    return last_idx

last_logged = get_last_idx_from_log(LOG_PATH)
start_idx = last_logged + 1
print("Resume from idx (TXT):", start_idx)

# Also accumulate to CSV (optional)
if os.path.isfile(CSV_PATH):
    preds = pd.read_csv(CSV_PATH).to_dict("records")
else:
    preds = []

# ----------------- Inference Loop ---------
log_f = open(LOG_PATH, "a", encoding="utf-8")

try:
    for idx, row in relations_test.iterrows():
        if idx < start_idx:
            continue

        t0 = time.perf_counter()
        try:
            examples = get_examples(row)
            
            PROMPT = FewShotPromptTemplate(
                examples=examples,
                example_prompt=example_prompt,
                prefix=prefix,
                suffix=suffix,
                input_variables=["WKT_A", "WKT_B"],
            )
            
            chain = LLMChain(llm=llm, prompt=PROMPT)
            pred = chain.invoke({'WKT_A': row['geometry_subject'], 'WKT_B': row['geometry']})
            pred_text = pred['text']
            ok = True
            err_msg = ""
        except Exception as e:
            pred_text = "(Unknown, disjoint, Unknown)"
            ok = False
            err_msg = repr(e)
        
        dt = time.perf_counter() - t0  # seconds

        rec = {
            "idx": idx,
            "objectid": row["objectid"],
            "subjectid": row["subjectid"],
            "geom_type_subject": row["geom_type_subject"],
            "predicate_actual": row["predicate"],
            "geom_type": row["geom_type"],
            "prediction": pred_text,
            "elapsed_sec": round(dt, 4),
            "model": MODEL,
            "mode": prompt_mode
        }

        # 1) append to TXT (JSON line) immediately
        log_f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        log_f.flush()

        # 2) keep CSV snapshot
        preds.append({
            "idx": idx,
            "objectid": row["objectid"],
            "subjectid": row["subjectid"],
            "output": pred_text,
            "text": pred_text,
            "elapsed_sec": dt
        })

        # Console progress
        actual_tuple = f"({row['geom_type_subject']},{row['predicate']},{row['geom_type']})"
        print(f"idx {idx:>3} | {('OK' if ok else 'ERR'):>3} | {dt:6.3f}s | pred: {pred_text} | actual: {actual_tuple}")
        if not ok:
            print("   ↳ error:", err_msg)

        # Save CSV every 50
        if (idx + 1) % 50 == 0:
            pd.DataFrame(preds).to_csv(CSV_PATH, index=False)
            print("---- progress ----")
            print(f"saved {idx+1} predictions to {CSV_PATH}")
            time.sleep(5)

finally:
    log_f.close()

# Final save
pd.DataFrame(preds).to_csv(CSV_PATH, index=False)
print(f"✅ Done. Saved {len(preds)} predictions to:\n- TXT (JSONL): {LOG_PATH}\n- CSV        : {CSV_PATH}")