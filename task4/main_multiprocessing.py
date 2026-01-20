"""
Optimized Task 4 Multiprocessing Script
- Faster multiprocessing using imap
- Reduced overhead from repeated ChatOllama initialization
- Cleaner and more maintainable
"""

import json
import traceback
import uuid
import os
import time
from datetime import datetime
from multiprocessing import Pool, cpu_count
from langchain_community.chat_models import ChatOllama
from langchain_core.messages import HumanMessage, SystemMessage

# ================= CONFIG =================
MODEL = "deepseek-r1:14b"
BASE_URL = "http://ollama.apps.crdig.ulaval.ca"
INPUT_FILE = "questions.jsonl"
OUTPUT_FILE = "experiment_results_deepseekr114b.jsonl"

TEMPERATURES = [0.0, 0.25]
MAX_QUESTIONS = 1400
NUM_PROCESSES = 4
PROCESS_TIMEOUT = 300

SYSTEM_PROMPT = (
    "You are a helpful assistant. I will give you a question about directions. "
    "The answer is either north, south, east, west. north-east, north-west, "
    "south-east or south-west. Please only reply with the answer. No yapping."
)
# ==========================================


# ---------- UTILITIES ----------

def load_questions(filename, max_questions):
    out = []
    with open(filename, "r", encoding="utf-8") as f:
        for line in f:
            if len(out) >= max_questions:
                break
            out.append(json.loads(line))
    print(f"📂 Loaded {len(out)} questions")
    return out


def get_completed_tasks(filename):
    done = set()
    if not os.path.exists(filename):
        return done

    print("🔎 Resuming… scanning previous results…")
    with open(filename, "r", encoding="utf-8") as f:
        for line in f:
            try:
                d = json.loads(line)
                temp = float(d["request"]["temperature"])
                qid = str(d["request"]["id"])
                done.add((temp, qid))
            except Exception:
                continue

    print(f"   → Found {len(done)} completed tasks.")
    return done


def save_results(results):
    """Writes multiple results at once for speed."""
    with open(OUTPUT_FILE, "a", encoding="utf-8") as f:
        for entry in results:
            f.write(json.dumps(entry) + "\n")


# ---------- WORKER FUNCTION ----------

def worker_init(model_name, base_url, system_prompt, timeout):
    """
    Called once per worker process.
    Creates the ChatOllama instance ONCE, not per task.
    """
    global LLM, SYS_PROMPT
    SYS_PROMPT = system_prompt

    LLM = ChatOllama(
        model=model_name,
        temperature=0,       # temp is set later dynamically
        base_url=base_url,
        timeout=timeout
    )


def process_single(task):
    """Runs one prediction using the LLM created in worker_init."""
    q_data, temp = task
    qid = str(q_data["id"])
    question = q_data["question"]

    start = time.time()

    try:
        # override temperature for this prediction
        LLM.temperature = temp

        msgs = [
            SystemMessage(content=SYS_PROMPT),
            HumanMessage(content=question),
        ]

        response = LLM.invoke(msgs)
        answer = response.content.strip()
        elapsed = round(time.time() - start, 3)

        entry = {
            "request": {
                "id": qid,
                "datetime": datetime.now().isoformat(),
                "messages": [
                    {"role": "system", "content": SYS_PROMPT},
                    {"role": "user", "content": question},
                ],
                "temperature": temp,
                "max_tokens": 1024,
            },
            "response": {
                "id": "msg_" + uuid.uuid4().hex[:24],
                "content": [{"text": answer, "type": "text"}],
                "model": LLM.model,
                "role": "assistant",
                "usage": {
                    "input_tokens": response.response_metadata.get("prompt_eval_count", 0),
                    "output_tokens": response.response_metadata.get("eval_count", 0),
                }
            },
            "timing": {
                "elapsed_seconds": elapsed,
                "processed_at": datetime.now().isoformat()
            }
        }

        return (True, qid, temp, elapsed, entry, None)

    except Exception as e:
        elapsed = round(time.time() - start, 3)
        return (False, qid, temp, elapsed, None, str(e))


# ---------- MAIN LOOP ----------

def run_experiments():
    questions = load_questions(INPUT_FILE, MAX_QUESTIONS)
    completed = get_completed_tasks(OUTPUT_FILE)

    for temp in TEMPERATURES:
        pending = [q for q in questions if (temp, str(q["id"])) not in completed]
        if not pending:
            print(f"⏭️ Temp {temp}: already done.")
            continue

        print(f"\n===== Temperature {temp}  ({len(pending)} tasks) =====")

        tasks = [(q, temp) for q in pending]

        batch_start = time.time()
        processed_entries = []

        with Pool(
            processes=NUM_PROCESSES,
            initializer=worker_init,
            initargs=(MODEL, BASE_URL, SYSTEM_PROMPT, PROCESS_TIMEOUT)
        ) as pool:

            for success, qid, t, elapsed, entry, err in pool.imap(process_single, tasks, chunksize=1):

                if success:
                    processed_entries.append(entry)
                    print(f"   QID {qid:<7} {elapsed:>7.3f}s  ✅")
                else:
                    print(f"   QID {qid:<7} ERROR → {err[:80]}")

        # Fast write
        save_results(processed_entries)

        print(f"✓ Temp {temp} done in {round(time.time() - batch_start, 2)}s")


def main():
    try:
        run_experiments()
        print("\n🎉 ALL EXPERIMENTS COMPLETED")
        print(f"📁 Results saved → {OUTPUT_FILE}")
    except Exception as e:
        print("❌ Fatal Error:", e)
        traceback.print_exc()


if __name__ == "__main__":
    main()
