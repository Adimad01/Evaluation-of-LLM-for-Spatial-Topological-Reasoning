# Task 4: LLM Temperature-Based Directional Reasoning Experiment

## Overview

**Task 4** is a **temperature sensitivity analysis experiment** that tests how different temperature settings affect an LLM's ability to answer **directional questions** (cardinal and ordinal directions: north, south, east, west, north-east, etc.).

This task is an extension or supplementary analysis to the main research workflow (Tasks 1-3), focusing specifically on how model **randomness/creativity** (controlled by temperature) impacts spatial reasoning accuracy for directional queries.

---

## Purpose

The experiment evaluates:
- **Temperature impact**: How varying temperature (0.0 to 1.9) affects directional answer consistency and accuracy.
- **Model behavior**: Whether a deterministic model (T=0.0) always gives correct answers, or if randomness helps/hurts performance.
- **Reproducibility**: Which temperature provides the most reliable responses for geospatial direction tasks.

### Context from Main Project
The main research (Tasks 1-3) assesses how LLMs understand:
- **Topological spatial relations** (touches, overlaps, contains, etc.)
- **Formal WKT geometries** (vector data representations)
- **Vernacular spatial descriptions** (everyday language for spatial relations)

**Task 4** complements this by isolating one specific reasoning task: **directional inference**, testing whether temperature settings systematically affect output quality.

---

## How It Works

### Input
- **`questions.jsonl`**: JSON Lines file containing directional questions, each with:
  - `id`: Unique question identifier
  - `question`: The directional question text (e.g., "If I'm at point A and want to go to point B, which direction?")

### Process
1. **Load questions** from `questions.jsonl`
2. **For each temperature** (0.0, 0.25, 0.5, 1.0, 1.5, 1.9):
   - Initialize an LLM (GPT-OSS via Ollama)
   - Test connection to the Ollama server
   - **For each question**:
     - Send a **system prompt** (strict format enforcement: "Reply with only a direction")
     - Get the LLM response at the current temperature
     - Log the result with metadata (ID, timestamp, temperature, tokens used, etc.)
3. **Resume from checkpoints**: If the script stops/crashes, it automatically skips already-processed (temperature, question_id) pairs.

### Output
- **`experiment_results.jsonl`**: Results file containing one JSON object per line:
  ```json
  {
    "request": {
      "id": "q_123",
      "datetime": "2025-11-27T14:30:00.123456",
      "messages": [
        {"role": "system", "content": "You are a helpful assistant..."},
        {"role": "user", "content": "Which direction is...?"}
      ],
      "temperature": 0.5,
      "max_tokens": 1024
    },
    "response": {
      "id": "msg_abc123...",
      "content": [{"text": "north", "type": "text"}],
      "model": "gpt-oss",
      "role": "assistant",
      "stop_reason": "end_turn",
      "stop_sequence": null,
      "type": "message",
      "usage": {
        "input_tokens": 150,
        "output_tokens": 2
      }
    }
  }
  ```

- **`answers.jsonl`**: (Optional) Likely a reference/ground-truth file for validation.

---

## Configuration

Located at the top of `main.py`:

| Parameter | Value | Meaning |
|-----------|-------|---------|
| `MODEL` | `"gpt-oss"` | Model name in your Ollama instance |
| `BASE_URL` | `"http://ollama.apps.crdig.ulaval.ca"` | Ollama server endpoint |
| `INPUT_FILE` | `"questions.jsonl"` | Input questions file |
| `OUTPUT_FILE` | `"experiment_results.jsonl"` | Where results are saved |
| `TEMPERATURES` | `[0.0, 0.25, 0.5, 1.0, 1.5, 1.9]` | Temperature values to test |
| `SYSTEM_PROMPT` | (see below) | Instructions for the LLM |

### System Prompt
```
You are a helpful assistant. I will give you a question about directions. 
The answer is either north, south, east, west, north-east, north-west, 
south-east or south-west. Please only reply with the answer. No yapping.
```

This **enforces strict output format**: only directional keywords, no extra text.

---

## Running the Experiment

### Prerequisites
1. **Ollama server** must be running at the configured BASE_URL (e.g., `http://ollama.apps.crdig.ulaval.ca`)
2. **Model `gpt-oss`** must be available in Ollama
3. **Python dependencies**: `langchain_community`, `langchain_core`

### How to Run
```bash
cd task4
python main.py
```

### What Happens
1. Loads questions from `questions.jsonl`
2. Scans `experiment_results.jsonl` to find already-completed (temperature, question_id) pairs
3. For each temperature (outer loop):
   - Initializes the LLM with that temperature
   - Tests the connection
   - Runs all incomplete questions (inner loop)
   - Logs each result to `experiment_results.jsonl`
4. Prints progress in the terminal (question IDs, status, errors)

### Resume Capability
If the script crashes or is interrupted:
- Simply re-run `python main.py`
- It will automatically **skip** any (temperature, question_id) pairs already in `experiment_results.jsonl`
- It will **resume** where it left off

---

## Expected Results

### Analysis Questions
After running the experiment, you would typically:
1. **Extract answers by temperature**: For each temperature, collect all answer texts
2. **Compute consistency**: How much do answers vary at different temperatures?
3. **Compare to ground truth** (`answers.jsonl`): What is the accuracy at each temperature?
4. **Statistical analysis**: 
   - Does T=0.0 (deterministic) give the best accuracy?
   - Do mid-range temperatures (0.5–1.0) provide a balance?
   - Does T>1.5 produce too much noise (wrong answers)?
5. **Visualizations**: 
   - Accuracy vs. Temperature plot
   - Confusion matrix for each temperature
   - Token usage patterns across temperatures

### Example Insights
- **T=0.0**: Always says "north" → high consistency, but maybe overfitted
- **T=0.5**: 90% accuracy, natural variation → good balance
- **T=1.9**: 60% accuracy, very creative/random → too unstable

---

## File Manifest

| File | Purpose |
|------|---------|
| `main.py` | Main experiment script (orchestrates LLM queries, checkpointing, logging) |
| `questions.jsonl` | Input: Directional questions (id + question text) |
| `experiment_results.jsonl` | Output: Full logs of all requests and responses |
| `answers.jsonl` | Reference/ground-truth answers (for validation) |
| `README.md` | This file |

---

## Key Features of the Code

1. **Checkpoint/Resume Logic**:
   - Reads existing results and skips completed tasks
   - Safe for interruptions (no partial duplicate entries)

2. **Connection Testing**:
   - Tests LLM connectivity before running each temperature batch
   - Skips batch if connection fails

3. **Structured Logging**:
   - Full request/response metadata (timestamps, token counts, message history)
   - JSON Lines format (one result per line, easy to parse and append)

4. **Error Handling**:
   - Catches and logs exceptions per question
   - Continues with next question if one fails
   - Provides traceback for debugging

5. **Batch Optimization**:
   - Checks if all questions for a temperature are done before initializing LLM
   - Avoids unnecessary model loads

---

## Connection to Tasks 1–3

| Task | Focus | Geometry Type |
|------|-------|---------------|
| **Task 1** | Topological relation classification | WKT geometries (polygons, lines, points) |
| **Task 2** | Semantic search for spatial relationships | Embedding-based retrieval |
| **Task 3** | Vernacular descriptions → formal predicates | Everyday language + formal spatial terms |
| **Task 4** | Temperature sensitivity on direction tasks | Simple cardinal/ordinal directions |

**Task 4** is **orthogonal** to Tasks 1–3: it doesn't focus on complex topological relations or geometry embeddings, but rather on **how LLM randomness affects even simple directional reasoning**.

---

## Next Steps

After running the experiment:
1. Parse `experiment_results.jsonl` to extract answers by temperature
2. Compare to ground truth in `answers.jsonl`
3. Compute metrics: accuracy, F1-score, consistency (std dev of answer entropy)
4. Plot results: accuracy vs. temperature
5. Write up findings in a supplementary report or paper section

---

## Troubleshooting

| Issue | Solution |
|-------|----------|
| Connection error to Ollama | Check BASE_URL is correct and Ollama server is running |
| Model not found | Ensure `gpt-oss` is in Ollama; run `ollama list` |
| File not found (questions.jsonl) | Ensure `questions.jsonl` is in the same directory as `main.py` |
| Results file keeps growing | This is expected; each run appends new results. Use checkpoint logic to skip duplicates. |
| Script hangs | LLM may be slow; increase timeout or check server load |

