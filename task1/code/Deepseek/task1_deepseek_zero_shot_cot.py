#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os, re, time, warnings, json
warnings.filterwarnings("ignore")

# ----------------- Config -----------------
MODEL = "deepseek-r1:14b"
MODEL_ABBR = "deepseek_14b"
prompt_mode = "zero_shot_cot"

# ----------------- Paths ------------------
BASE_DIR = os.path.dirname(__file__) if "__file__" in globals() else os.getcwd()

def first_existing(*paths):
    for p in paths:
        if os.path.exists(p):
            return os.path.abspath(p)
    return None

DATA_DIR = first_existing(
    os.path.join(BASE_DIR, "..", "dataset", "input"),
    os.path.join(BASE_DIR, "dataset", "input"),
)
if not DATA_DIR:
    raise FileNotFoundError("Could not locate dataset/input. Tried ../dataset/input and ./dataset/input")

OUT_DIR = os.path.join(BASE_DIR, "dataset", "result", "temp")
os.makedirs(OUT_DIR, exist_ok=True)

CSV_PATH = os.path.join(OUT_DIR, f"task1_{MODEL_ABBR}_{prompt_mode}.csv")
LOG_PATH = os.path.join(OUT_DIR, f"task1_{MODEL_ABBR}_{prompt_mode}.txt")

print("BASE_DIR :", os.path.abspath(BASE_DIR))
print("DATA_DIR :", DATA_DIR)
print("OUT_DIR  :", os.path.abspath(OUT_DIR))

# ----------------- Imports ----------------
import pandas as pd
import numpy as np
import geopandas as gpd
import shapely

from langchain_ollama import ChatOllama
from langchain_core.prompts import ChatPromptTemplate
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

relations_test = relations[relations["idx"] < 40].reset_index(drop=True)

# ----------------- Enhanced Zero-Shot CoT Prompt -----------------
SYSTEM_PROMPT = """You are a spatial reasoning expert. You will be given two geometries (A and B) in WKT format.

Your task: Classify their spatial relationship using exactly ONE of these DE-9IM predicates:
- contains: A contains B
- within: A is within B
- touches: A and B touch at boundaries but don't overlap
- equals: A and B are spatially equal
- crosses: A and B cross each other
- disjoint: A and B don't intersect
- overlaps: A and B partially overlap

Important rules:
1. If A equals B, only return 'equals' (not 'within' or 'contains')
2. Your predicate MUST satisfy DE-9IM dimensional constraints for the given geometry types
3. Geometry types are: Point, LineString, or Polygon

Output format requirements:
- Provide step-by-step spatial reasoning
- End with: ANSWER: (Geometry Type A, PREDICATE, Geometry Type B)
- Use only the predicate names listed above
"""

USER_PROMPT = """
Geometry A: {WKT_A}
Geometry B: {WKT_B}
"""

AI_PROMPT = """
Let me analyze this step by step:

1. First, I'll identify the geometry types
2. Then, I'll examine their spatial relationship
3. Finally, I'll determine which predicate applies

"""

PROMPT = ChatPromptTemplate.from_messages(
    [
        ("system", SYSTEM_PROMPT),
        ("user", USER_PROMPT),
        ("ai", AI_PROMPT),
    ],
)

# ----------------- LLM Setup -----------------
llm = ChatOllama(model=MODEL, temperature=0.2)
chain = LLMChain(llm=llm, prompt=PROMPT)

# ----------------- Resume from TXT --------
def get_last_idx_from_log(path: str) -> int:
    if not os.path.isfile(path) or os.path.getsize(path) == 0:
        return -1
    last_idx = -1
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            try:
                rec = json.loads(line.strip())
                if "idx" in rec:
                    last_idx = max(last_idx, rec["idx"])
            except Exception:
                continue
    return last_idx

last_logged = get_last_idx_from_log(LOG_PATH)
start_idx = last_logged + 1
print("Resume from idx:", start_idx)

# ----------------- Inference Loop ---------
preds = []
log_f = open(LOG_PATH, "a", encoding="utf-8")

try:
    for idx, row in relations_test.iterrows():
        if idx < start_idx:
            continue

        t0 = time.perf_counter()
        try:
            pred = chain.invoke({'WKT_A': row['geometry_subject'], 'WKT_B': row['geometry']})
            text = pred['text']
            k = text.find('ANSWER: ')
            output = text[k + 8:] if k != -1 else "(Unknown, disjoint, Unknown)"
            ok = True
            err_msg = ""
        except Exception as e:
            text = ""
            output = "(Unknown, disjoint, Unknown)"
            ok = False
            err_msg = repr(e)
        dt = round(time.perf_counter() - t0, 3)

        rec = {
            "idx": idx,
            "subjectid": row["subjectid"],
            "objectid": row["objectid"],
            "geom_type_subject": row["geom_type_subject"],
            "geom_type": row["geom_type"],
            "predicate_actual": row["predicate"],
            "prediction": output,
            "raw": text,
            "elapsed_sec": dt,
            "ok": ok,
            "error": err_msg,
            "model": MODEL,
            "mode": prompt_mode,
        }

        preds.append(rec)
        log_f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        log_f.flush()

        print(f"idx {idx:>3} | {('OK' if ok else 'ERR'):>3} | {dt:5.2f}s | pred: {output.strip()} | actual: ({row['geom_type_subject']},{row['predicate']},{row['geom_type']})")

        if (idx + 1) % 50 == 0:
            pd.DataFrame(preds).to_csv(CSV_PATH, index=False)
            print(f"---- saved progress: {idx+1} predictions to {CSV_PATH}")
            time.sleep(5)

finally:
    log_f.close()

pd.DataFrame(preds).to_csv(CSV_PATH, index=False)
print(f"✅ Done. Saved {len(preds)} predictions to:\n- TXT (JSONL): {LOG_PATH}\n- CSV        : {CSV_PATH}")