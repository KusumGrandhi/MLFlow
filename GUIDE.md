# MLflow GenAI POC - Complete Guide

**Everything you need to know about setup, usage, evaluation, and troubleshooting.**

---

## Table of Contents

1. [Installation & Setup](#installation--setup)
2. [Understanding Metrics](#understanding-metrics)
3. [MLflow UI Navigation](#mlflow-ui-navigation)
4. [Evaluation Deep-Dive](#evaluation-deep-dive)
5. [Prompt Management](#prompt-management)
6. [Prompt Optimization Demo](#prompt-optimization-demo)
7. [Architecture](#architecture)
8. [Troubleshooting](#troubleshooting)

---

## Installation & Setup

### Prerequisites
- Python 3.9+
- OpenAI API key
- Git

### Step-by-Step Installation

```bash
# 1. Clone repository
git clone https://github.com/your-org/mlflow-poc.git
cd mlflow-poc

# 2. Create virtual environment
python -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Set up environment variables
cp .env.example .env
# Edit .env and add your OPENAI_API_KEY

# 5. Initialize prompts (one-time setup)
python initialize_prompts.py

# 6. Test installation
python run_agent.py --question "Test installation"
```

### Verify Setup

```bash
mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5002
# Open http://localhost:5002
```

---

## Understanding Metrics

### Native MLflow Scorers (pass/fail)

The evaluation uses MLflow's built-in LLM judges (`mlflow.genai.scorers`). Each scorer produces a **pass/fail** result per sample. Aggregate metrics are reported as **mean (0.0 to 1.0)** across all samples.

#### Correctness
**What it measures:** Is the response factually correct given the expected answer?

- Uses `mlflow.genai.scorers.Correctness()`
- Compares agent output against the `expectations.expected_response` field
- Metric: `correctness/mean`
- **Target:** > 0.8

#### Relevance to Query
**What it measures:** Does the response address the user's question?

- Uses `mlflow.genai.scorers.RelevanceToQuery()`
- Evaluates how well the output matches the input question
- Metric: `relevance_to_query/mean`
- **Target:** > 0.8

#### Conciseness (Custom Guideline)
**What it measures:** Is the response appropriately concise?

- Uses `mlflow.genai.scorers.Guidelines()` with custom rules:
  - "The response should be concise and to the point."
  - "Avoid unnecessary filler, repetition, or overly verbose explanations."
  - "Provide the answer directly without excessive preamble."
- Metric: `conciseness/mean`
- **Target:** > 0.7

### Execution Metrics

- **Execution Time** - Total time from question to answer (target: < 5s)
- **Token Usage** - Input + output tokens (track costs)
- **Tool Calls** - Number of tools invoked
- **Category** - Question classification (weather/math/search/general)

---

## MLflow UI Navigation

### Accessing MLflow

```bash
mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5002
# Open: http://localhost:5002
```

### Inside an Experiment

When you click into an experiment, the sidebar shows:

#### Observability
- **Traces** - Full execution traces for every agent run
- **Sessions** - Grouped trace sessions

#### Evaluation
- **Judges** - Registered LLM judges (Correctness, Relevance to Query, Conciseness). These are registered via `scorer.register()` in `evaluation.py`.
- **Datasets** - Evaluation datasets
- **Evaluation runs** - Per-row scores from `mlflow.genai.evaluate()` runs

#### Prompts & versions
- **Prompts** - All prompts linked to this experiment (router, agent, formatter, plus any experiment-specific prompts). Prompts are linked automatically when registered or loaded after `mlflow.set_experiment()`.
- **Agent versions** - Tracked agent versions

### Traces Tab (Most Important)

Shows complete execution flow grouped as a session:
```
langgraph_agent_session (5.7s)
├── router_node (1.2s)
│   └── LLM Call: gpt-4o-mini (200ms)
├── agent_node (2.8s)
│   ├── LLM Call: gpt-4o-mini (300ms)
│   └── Tool: weather_tool (800ms)
└── formatter_node (1.7s)
    └── LLM Call: gpt-4o-mini (350ms)
```

**What to analyze:**
- Which node takes longest?
- Were correct tools used?
- Token usage per LLM call
- Where did errors occur?

### Comparing Runs

1. Select 2+ runs (checkboxes)
2. Click "Compare"
3. View side-by-side: parameters, metrics, charts

---

## Evaluation Deep-Dive

### Running Evaluations

```bash
# Quick test (3 samples)
python run_evaluation.py --num-samples 3

# Full suite (15 samples)
python run_evaluation.py

# Custom sample count
python run_evaluation.py --num-samples 10
```

### What Happens During Evaluation

1. Prompts are registered to the experiment (appear in Prompts tab)
2. Judges are registered to the experiment (appear in Judges tab)
3. For each question in `eval_dataset.json`:
   - Agent generates a response via the LangGraph workflow
   - MLflow native scorers evaluate the response
   - Scores and traces are logged to the MLflow run

### Test Dataset

`eval_dataset.json` contains 15 questions:
- 4 weather questions
- 5 math questions
- 3 search questions
- 3 general questions

Each entry has:
```json
{
  "inputs": {"question": "What's the weather in Seattle?"},
  "expectations": {"expected_response": "The response should include current weather conditions for Seattle."}
}
```

### Evaluation Results

**In MLflow UI:**
- Go to experiment -> Evaluation runs tab
- View per-row scores for each sample
- Aggregate metrics:
  - `correctness/mean`
  - `relevance_to_query/mean`
  - `conciseness/mean`

### Interpreting Results

**Good Performance:**
- correctness/mean > 0.8
- relevance_to_query/mean > 0.8
- conciseness/mean > 0.7

**Needs Improvement:**
- Any metric below 0.5
- Check traces for low-scoring runs to identify issues

---

## Prompt Management

### Prompts in Code

`prompts.py` contains:
- `ROUTER_SYSTEM_PROMPT` - Question classification
- `AGENT_SYSTEM_PROMPT` - Tool usage instructions
- `FORMATTER_SYSTEM_PROMPT` - Response formatting

Each has a getter function (`get_router_prompt()`, `get_agent_prompt()`, `get_formatter_prompt()`) that checks for runtime overrides before returning the default.

### Runtime Prompt Overrides

```python
from prompts import set_prompt_override, clear_prompt_overrides

# Override the formatter at runtime
set_prompt_override("formatter", my_custom_template)

# ... run evaluation ...

# Restore defaults
clear_prompt_overrides()
```

This is used by `run_optimization_demo.py` to swap prompts without modifying `agent.py`.

### Experiment-Level Prompts

Prompts appear in an experiment's "Prompts & versions" tab when they are registered or loaded **after** `mlflow.set_experiment()` is called. Both `run_evaluation.py` and `run_optimization_demo.py` do this automatically via `register_all_prompts()`.

### Versioning Behavior

**Key principle:** Only creates new version when content changes.

**When versions are created:**
- First-time registration: `python initialize_prompts.py`
- After editing prompts.py: `python initialize_prompts.py --update`

**When versions are NOT created:**
- Running `run_evaluation.py` (reuses existing if content unchanged)
- Multiple runs with same prompts

### Updating Prompts

```bash
# 1. Edit prompts.py
nano prompts.py

# 2. Register new version
python initialize_prompts.py --update

# 3. Test changes
python run_evaluation.py --num-samples 3

# 4. Compare in MLflow UI
# Select old and new evaluation runs -> Compare
```

---

## Prompt Optimization Demo

### What It Does

`run_optimization_demo.py` runs the full optimization loop:

1. **Phase 1 (Bad prompt):** Registers a deliberately terrible formatter prompt ("Respond with ONLY a single word") and evaluates 5 samples. Scores will be low.

2. **Phase 2 (Auto-optimize):** Feeds the bad prompt and low scores to GPT-4o, which generates an improved formatter prompt. Registers it as version 2.

3. **Phase 3 (Improved prompt):** Evaluates the same 5 samples with the improved prompt. Scores should be significantly better.

4. **Phase 4 (Cleanup):** Clears overrides, prints a side-by-side comparison table.

### Running It

```bash
python run_optimization_demo.py
mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5002
```

### What Shows Up in the Dashboard

| Tab | What you'll see |
|-----|----------------|
| **Overview** | 2 runs: `prompt_v1` (bad) and `prompt_v2` (improved) |
| **Run params** | `prompt_version=1` vs `prompt_version=2`, `prompt_name=experiment-formatter-prompt` |
| **Evaluation runs** | Per-row scores for both runs |
| **Judges** | Correctness, Relevance to Query, Conciseness |
| **Prompts** | `experiment-formatter-prompt` v1 (bad) and v2 (improved), plus base prompts |

### Expected Results

| Metric | v1 (bad) | v2 (improved) |
|--------|----------|---------------|
| correctness/mean | ~0.4 | ~1.0 |
| relevance_to_query/mean | ~0.4 | ~1.0 |
| conciseness/mean | ~0.4 | ~0.4-0.6 |

## Architecture

### Agent Workflow

```
User Question
    |
[Router Node]
  LLM classifies question
  Categories: weather/math/search/general
    |
[Agent Node]
  LangChain ReAct agent
  Tools: weather_tool, calculator_tool, search_tool
    |
[Formatter Node]
  LLM polishes response (uses get_formatter_prompt(), supports runtime overrides)
    |
Final Answer
```

### Components

| File | Purpose |
|------|---------|
| `agent.py` | LangGraph 3-node StateGraph with Router, Agent, Formatter nodes |
| `tools.py` | Mock tools: weather, calculator, search |
| `prompts.py` | Prompt templates, runtime override mechanism (`set_prompt_override`/`clear_prompt_overrides`), MLflow Prompt Registry integration |
| `evaluation.py` | Native MLflow scorers (Correctness, RelevanceToQuery, Guidelines) + `register_scorers()` for experiment-level judge registration |
| `run_agent.py` | Single question execution with MLflow tracing |
| `run_evaluation.py` | Batch evaluation using `mlflow.genai.evaluate()`. Registers prompts and judges to the experiment. |
| `run_optimization_demo.py` | Self-contained demo: bad prompt -> evaluate -> auto-optimize with GPT-4o -> re-evaluate |
| `initialize_prompts.py` | One-time prompt registry setup |
| `prompt_optimizer.py` | AI-powered prompt improvement utilities |

### How Prompts Link to Experiments

MLflow prompts are globally registered but automatically linked to experiments via the `_mlflow_experiment_ids` tag. This happens when `mlflow.genai.register_prompt()` or `mlflow.genai.load_prompt()` is called after `mlflow.set_experiment()`. Both `run_evaluation.py` and `run_optimization_demo.py` call `register_all_prompts()` after setting the experiment, which triggers this linking.

### How Judges Link to Experiments

Native MLflow scorers (Correctness, RelevanceToQuery, Guidelines) are ephemeral when passed to `mlflow.genai.evaluate()` -- they run but don't appear in the Judges tab. To make them visible, `register_scorers()` in `evaluation.py` calls `scorer.register()` on each scorer, which persists them in the experiment's Judges tab.

---

## Troubleshooting

### "Module not found"
```bash
source venv/bin/activate
pip install -r requirements.txt
```

### "OpenAI API key not found"
Check `.env` file exists with `OPENAI_API_KEY=sk-...`

### Evaluation takes too long
```bash
python run_evaluation.py --num-samples 3
```

### MLflow UI not showing traces
- Ensure MLflow version >= 3.0
- Check autolog is enabled (it is by default in run scripts)
- Verify tracking URI: `sqlite:///mlflow.db`

### Prompts not appearing in experiment
- Make sure `mlflow.set_experiment()` is called **before** any `register_prompt()` or `load_prompt()` calls
- Both `run_evaluation.py` and `run_optimization_demo.py` handle this automatically

### Judges not appearing in experiment
- Judges must be explicitly registered with `scorer.register()` -- passing them to `mlflow.genai.evaluate()` alone is not enough
- Both `run_evaluation.py` and `run_optimization_demo.py` call `register_scorers()` automatically

---

## Adding New Judges

To add a new scorer to both evaluation and the Judges tab:

1. Edit `evaluation.py` -- add it to `get_default_scorers()`:

```python
from mlflow.genai.scorers import Correctness, RelevanceToQuery, Guidelines, Safety

def get_default_scorers():
    return [
        Correctness(),
        RelevanceToQuery(),
        Guidelines(
            name="conciseness",
            guidelines=["The response should be concise and to the point.", ...],
        ),
        Safety(),  # New scorer
    ]
```

2. Since `register_scorers()` iterates over `get_default_scorers()`, the new scorer will be automatically registered to the experiment's Judges tab on the next run.

## Adding New Tools

Edit `tools.py`:

```python
@tool
def my_new_tool(input: str) -> str:
    """Tool description."""
    return f"Result for {input}"
```

Add to `ALL_TOOLS` list.

---

**Need more help?** Check the MLflow docs: https://mlflow.org/docs/latest/genai/
