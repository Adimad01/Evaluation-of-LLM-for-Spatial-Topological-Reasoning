import json
import traceback
import uuid
import os
from datetime import datetime
from langchain_community.chat_models import ChatOllama
from langchain_core.messages import HumanMessage, SystemMessage

# ================= CONFIGURATION =================
# The model name as it appears in your Ollama instance
MODEL = "deepseek-r1:14b" 
BASE_URL = "http://ollama.apps.crdig.ulaval.ca"
INPUT_FILE = "questions.jsonl"
OUTPUT_FILE = "experiment_results_deepseekr114b.jsonl"
TEMPERATURES = [0.0, 0.25, 0.5, 1]

# The system prompt strictly enforcing the answer format
SYSTEM_PROMPT = (
    "You are a helpful assistant. I will give you a question about directions. "
    "The answer is either north, south, east, west. north-east, north-west, "
    "south-east or south-west. Please only reply with the answer. No yapping."
)
# =================================================

def load_questions(filename, max_questions=1400):
    """Reads questions from the jsonl file (limited to max_questions)."""
    q_list = []
    try:
        with open(filename, 'r', encoding='utf-8') as f:
            for line_num, line in enumerate(f, 1):
                if line.strip():
                    q_list.append(json.loads(line))
                    if len(q_list) >= max_questions:
                        break
        print(f"📂 Loaded {len(q_list)} questions from {filename} (max: {max_questions})")
        return q_list
    except FileNotFoundError:
        print(f"❌ Error: Could not find {filename}. Please ensure the file exists.")
        return []

def get_completed_tasks(filename):
    """
    Scans the output file to find which (temperature, question_id) pairs 
    have already been processed.
    """
    completed = set()
    if not os.path.exists(filename):
        return completed
    
    print("🔎 Scanning existing results to resume progress...")
    try:
        with open(filename, 'r', encoding='utf-8') as f:
            for line in f:
                line = line.strip()
                if not line: continue
                try:
                    data = json.loads(line)
                    # We track progress based on Temperature and Request ID
                    # Ensure we handle float/string conversions consistently
                    temp = float(data['request']['temperature'])
                    q_id = str(data['request']['id'])
                    completed.add((temp, q_id))
                except (KeyError, ValueError, json.JSONDecodeError):
                    # Ignore corrupted lines or incomplete writes
                    continue
    except Exception as e:
        print(f"⚠️  Warning: Error reading existing file ({e}). Starting fresh.")
        
    print(f"   Found {len(completed)} completed tasks.")
    return completed

def save_result(result_obj, filename):
    """Appends a single result to the output file."""
    with open(filename, 'a', encoding='utf-8') as f:
        f.write(json.dumps(result_obj) + "\n")

def run_experiments():
    questions = load_questions(INPUT_FILE)
    if not questions:
        return

    # Load the set of already completed tasks
    completed_tasks = get_completed_tasks(OUTPUT_FILE)

    print(f"🌡️  Temperatures to test: {TEMPERATURES}")

    # --- Outer Loop: Temperature ---
    for temp in TEMPERATURES:
        print("\n" + "=" * 60)
        print(f"🔄 STARTING BATCH: Temperature {temp}")
        print("=" * 60)

        # Check if this entire batch is already done to avoid initializing LLM unnecessarily
        # (Optional optimization, but good for speed)
        batch_ids = [str(q.get('id')) for q in questions]
        if all((float(temp), qid) in completed_tasks for qid in batch_ids):
            print(f"⏭️  All questions for Temp {temp} are already done. Skipping batch.")
            continue

        # Initialize LLM with current temperature
        try:
            llm = ChatOllama(
                model=MODEL,
                temperature=temp,
                base_url=BASE_URL
            )
            print(f"✅ LLM initialized: {MODEL} @ Temp {temp}")
        except Exception as e:
            print(f"❌ Error initializing LLM: {e}")
            traceback.print_exc()
            continue

        # Connection Test
        try:
            # Only test connection if we actually have work to do in this batch
            print("   Testing connection...")
            llm.invoke([HumanMessage(content="Reply with exactly: TEST OK")])
            print("   ✅ Connection successful!")
        except Exception as e:
            print(f"   ❌ Connection test failed: {e}")
            print("   ⚠️  Skipping this temperature due to connection failure.")
            continue

        # --- Inner Loop: Questions ---
        for i, q_data in enumerate(questions):
            # We use the ID from the file, or fallback to index if missing
            q_id = str(q_data.get('id', i + 1))
            q_text = q_data.get('question')
            
            # CHECKPOINT LOGIC: Skip if done
            if (float(temp), q_id) in completed_tasks:
                print(f"   ⏭️  Skipping QID {q_id} (Already exists)")
                continue

            print(f"   Processing QID {q_id}...", end="", flush=True)
            
            # Construct Messages
            messages_payload = [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": q_text}
            ]
            
            langchain_msgs = [
                SystemMessage(content=SYSTEM_PROMPT),
                HumanMessage(content=q_text)
            ]

            # Metadata for the request log
            msg_uuid = f"msg_{uuid.uuid4().hex[:24]}"
            timestamp = datetime.now().isoformat()

            try:
                # Invoke Model
                response = llm.invoke(langchain_msgs)
                answer_text = response.content.strip()

                # Construct the exact JSON structure requested
                log_entry = {
                    "request": {
                        "id": q_id, # Using the actual ID from file
                        "datetime": timestamp,
                        "messages": messages_payload,
                        "temperature": temp,
                        "max_tokens": 1024
                    },
                    "response": {
                        "id": msg_uuid,
                        "content": [{"text": answer_text, "type": "text"}],
                        "model": MODEL,
                        "role": "assistant",
                        "stop_reason": "end_turn",
                        "stop_sequence": None,
                        "type": "message",
                        "usage": {
                            "input_tokens": response.response_metadata.get('prompt_eval_count', 0),
                            "output_tokens": response.response_metadata.get('eval_count', 0)
                        }
                    }
                }

                save_result(log_entry, OUTPUT_FILE)
                
                # Update in-memory checkpoint so we don't repeat if loop logic gets complex
                completed_tasks.add((float(temp), q_id)) 
                print(" [Done]")

            except Exception as e:
                print(f"\n   ❌ Error on QID {q_id}: {e}")
                traceback.print_exc()

if __name__ == "__main__":
    run_experiments()