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

DATA_DIR = first_existing(
    os.path.join(BASE_DIR, "..", "dataset", "input"),
    os.path.join(BASE_DIR, "dataset", "input"),
)
if not DATA_DIR:
    raise FileNotFoundError("Could not locate dataset/input. Tried ../dataset/input and ./dataset/input")

OUT_DIR = os.path.join(BASE_DIR, "dataset", "result", "temp")
os.makedirs(OUT_DIR, exist_ok=True)

CSV_PATH = os.path.join(OUT_DIR, f"task1_{MODEL_ABBR}_few_shot_cot.csv")
LOG_PATH = os.path.join(OUT_DIR, f"task1_{MODEL_ABBR}_few_shot_cot.txt")  # JSONL text log

print("BASE_DIR :", os.path.abspath(BASE_DIR))
print("DATA_DIR :", DATA_DIR)
print("OUT_DIR  :", os.path.abspath(OUT_DIR))

# ----------------- Imports ----------------
import pandas as pd
import numpy as np
import geopandas as gpd  
import shapely          

from langchain_ollama import ChatOllama
try:
    from langchain.schema import HumanMessage, SystemMessage, AIMessage
    USE_CHAIN = True
except Exception:
    USE_CHAIN = False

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

# ----------------- FEW-SHOT CoT PROMPT -----------------
SYSTEM_PROMPT = """You will be given the WKT format of geometries for a subject A and a reference object B.
Classify their spatial relation into one of the following predicates ONLY: contains, within, touches, equals, crosses, disjoint, overlaps.
Predicates follow DE-9IM (OGC). If A equals B, do not return 'within' or 'contains'.

STRICT OUTPUT FORMAT:
<answer>(Geometry type A, PREDICATE, geometry type B)</answer>

Notes:
- Geometry types: Point, LineString, Polygon (capitalize exactly).
- PREDICATE must be exactly one of: contains, within, touches, equals, crosses, disjoint, overlaps.
- Think step by step about interiors, boundaries, and exteriors before giving the final answer.
- Do not include any text outside the <answer> tag.
"""

FEW_SHOT_EXAMPLES_COT = [
    (
        "POINT (1 1)",
        "POINT (1 1)",
        """The two points have the same coordinates. Their interiors coincide, and boundaries are identical. 
Therefore, the relation is equals.
<answer>(Point, equals, Point)</answer>"""
    ),
    (
        "POINT (5 5)",
        "POLYGON ((0 0, 0 2, 2 2, 2 0, 0 0))",
        """The point lies outside the polygon. The interiors do not intersect, and the point is not on the boundary.
Therefore, the relation is disjoint.
<answer>(Point, disjoint, Polygon)</answer>"""
    ),
    (
        "POINT (1 1)",
        "POLYGON ((0 0, 0 3, 3 3, 3 0, 0 0))",
        """The point lies strictly inside the polygon. The interior of the point is contained in the polygon’s interior. 
Therefore, the relation is within.
<answer>(Point, within, Polygon)</answer>"""
    ),
    (
        "POLYGON ((0 0, 0 4, 4 4, 4 0, 0 0))",
        "POINT (2 2)",
        """The point lies inside the polygon. From A’s perspective (polygon), it contains the point. 
Therefore, the relation is contains.
<answer>(Polygon, contains, Point)</answer>"""
    ),
    (
        "POINT (0 1)",
        "POLYGON ((0 0, 0 2, 2 2, 2 0, 0 0))",
        """The point lies exactly on the polygon boundary. 
Therefore, the relation is touches.
<answer>(Point, touches, Polygon)</answer>"""
    ),
]

USER_PROMPT = "Geometry A: {WKT_A}\nGeometry B: {WKT_B}\nLet's think step by step."

# ----------------- LLM Setup -----------------
def build_fewshot_messages(wkt_a: str, wkt_b: str):
    messages = [SystemMessage(content=SYSTEM_PROMPT)]
    for A, B, Y in FEW_SHOT_EXAMPLES_COT:
        messages.append(HumanMessage(content=f"Geometry A: {A}\nGeometry B: {B}\nLet's think step by step."))
        messages.append(AIMessage(content=Y))
    messages.append(HumanMessage(content=USER_PROMPT.format(WKT_A=wkt_a, WKT_B=wkt_b)))
    return messages

if USE_CHAIN:
    llm = ChatOllama(model=MODEL, temperature=0.2)
    def call_llm(wkt_a: str, wkt_b: str) -> str:
        msgs = build_fewshot_messages(wkt_a, wkt_b)
        resp = llm.invoke(msgs)
        return getattr(resp, "content", resp)
else:
    llm = ChatOllama(model=MODEL, temperature=0.2)
    FEW_SHOT_BLOCKS = []
    for A, B, Y in FEW_SHOT_EXAMPLES_COT:
        FEW_SHOT_BLOCKS.append(f"USER:\nGeometry A: {A}\nGeometry B: {B}\nLet's think step by step.\n\nASSISTANT:\n{Y}")
    FEW_SHOT_TEXT = (
        SYSTEM_PROMPT
        + "\n\n"
        + "\n\n".join(FEW_SHOT_BLOCKS)
        + "\n\nUSER:\n" + USER_PROMPT
    )
    def call_llm(wkt_a: str, wkt_b: str) -> str:
        prompt = FEW_SHOT_TEXT.format(WKT_A=wkt_a, WKT_B=wkt_b)
        resp = llm.invoke(prompt)
        return getattr(resp, "content", resp)

# ----------------- Resume from TXT --------
def get_last_idx_from_log(path: str) -> int:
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

if os.path.isfile(CSV_PATH):
    preds = pd.read_csv(CSV_PATH).to_dict("records")
else:
    preds = []

# Regex for predicate sanity check
predicates = ["contains", "within", "touches", "equals", "crosses", "disjoint", "overlaps"]
pattern = re.compile(r"\b(" + "|".join(map(re.escape, predicates)) + r")\b", flags=re.IGNORECASE)

def extract_answer(text: str) -> str:
    """Extract only the <answer> block, stripping reasoning if present."""
    t = (text or "").strip()
    if "<answer>" in t:
        try:
            t = t.split("<answer>", 1)[1].split("</answer>", 1)[0]
        except Exception:
            pass
    t = " ".join(t.split())
    if pattern.search(t) and "(" not in t:
        t = "(" + t + ")"
    if not t.startswith("("):
        m = re.search(r"\(([^\)]*?,\s*(?:contains|within|touches|equals|crosses|disjoint|overlaps)\s*,[^\)]*?)\)", text, flags=re.I)
        if m:
            t = m.group(0)
        elif pattern.search(t):
            pred = pattern.search(t).group(1).lower()
            t = f"(Unknown, {pred}, Unknown)"
        else:
            t = "(Unknown, disjoint, Unknown)"
    return f"<answer>{t}</answer>"

# ----------------- Inference Loop ---------
log_f = open(LOG_PATH, "a", encoding="utf-8")

try:
    for idx, row in relations_test.iterrows():
        if idx < start_idx:
            continue

        t0 = time.perf_counter()
        try:
            pred_raw = call_llm(row["geometry_subject"], row["geometry"])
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
            "idx": idx,
            "objectid": row["objectid"],
            "subjectid": row["subjectid"],
            "geom_type_subject": row["geom_type_subject"],
            "predicate_actual": row["predicate"],
            "geom_type": row["geom_type"],
            "prediction": pred_text,
            "raw": pred_raw,
            "elapsed_sec": round(dt, 4),
            "model": MODEL,
            "mode": "few_shot_cot"
        }

        log_f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        log_f.flush()

        preds.append({
            "idx": idx,
            "objectid": row["objectid"],
            "subjectid": row["subjectid"],
            "output": pred_text,
            "text": pred_raw,
            "elapsed_sec": dt
        })

        actual_tuple = f"({row['geom_type_subject']},{row['predicate']},{row['geom_type']})"
        print(f"idx {idx:>3} | {('OK' if ok else 'ERR'):>3} | {dt:6.3f}s | pred: {pred_text} | actual: {actual_tuple}")
        if not ok:
            print("   ↳ error:", err_msg)

        if (idx + 1) % 50 == 0:
            pd.DataFrame(preds).to_csv(CSV_PATH, index=False)
            print("---- progress ----")
            print(f"saved {idx+1} predictions to {CSV_PATH}")

finally:
    log_f.close()

pd.DataFrame(preds).to_csv(CSV_PATH, index=False)
print(f"✅ Done. Saved {len(preds)} predictions to:\n- TXT (JSONL): {LOG_PATH}\n- CSV        : {CSV_PATH}")
