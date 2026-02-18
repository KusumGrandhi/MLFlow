# MLflow GenAI POC: LangGraph + LangChain Agent

Production-ready MLflow evaluation system with LangGraph agent, automatic tracing, prompt registry, and native LLM-as-judge evaluation.

## Features

- **LangGraph Agent** - 3-node workflow (Router -> Agent -> Formatter)
- **Session-Level Tracing** - All nodes grouped under one session ID in MLflow
- **Prompt Registry** - Versioned prompts linked to experiments
- **Native LLM Judges** - MLflow built-in scorers (Correctness, Relevance, Conciseness)
- **3 Tools** - Weather, calculator, search
- **Batch Evaluation** - 15 test cases with `mlflow.genai.evaluate()`
- **Prompt Optimization Demo** - Bad prompt -> evaluate -> auto-improve -> re-evaluate

## Quick Start

### 1. Setup
```bash
cd mlflow_poc

python -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate

pip install -r requirements.txt

# Set up environment
cp .env.example .env
# Edit .env and add your OPENAI_API_KEY

# Initialize prompts (one-time)
python initialize_prompts.py
```

### 2. Run Agent
```bash
python run_agent.py --question "What's the weather in Tokyo?"

mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5002
# Open: http://localhost:5002
```

### 3. Run Evaluation
```bash
# Quick test (3 samples)
python run_evaluation.py --num-samples 3

# Full evaluation (15 samples)
python run_evaluation.py
```

### 4. Run Prompt Optimization Demo
```bash
# Full loop: bad prompt -> evaluate -> auto-optimize -> re-evaluate
python run_optimization_demo.py
```

## What You Get

### In MLflow UI (http://localhost:5002):

**Experiments:**
- `GenAI_POC_Evaluation` - Batch evaluations with prompts and judges
- `Prompt_Optimization_Demo` - Prompt optimization runs (v1 bad vs v2 improved)

**Inside Each Experiment:**
- **Overview** - Runs with params (`prompt_version`, `prompt_name`, etc.)
- **Traces** - Visual execution tree with all LLM calls, tool usage, tokens
- **Evaluation runs** - Per-row scores from native MLflow judges
- **Judges** - Registered LLM judges (Correctness, Relevance to Query, Conciseness)
- **Prompts & versions** - All prompts linked to the experiment with version history

**Metrics (pass/fail, aggregated as mean 0.0-1.0):**
- `correctness/mean` - Is the answer factually correct?
- `relevance_to_query/mean` - Does it address the user's question?
- `conciseness/mean` - Is it appropriately concise?

## Common Commands

```bash
source venv/bin/activate

# Run agent
python run_agent.py --question "Calculate 25 * 17"

# Evaluate
python run_evaluation.py --num-samples 5

# Prompt optimization demo
python run_optimization_demo.py

# Update prompts (after editing prompts.py)
python initialize_prompts.py --update

# Start MLflow UI
mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5002
```

## Project Structure

```
mlflow_poc/
├── agent.py                  # LangGraph workflow (Router -> Agent -> Formatter)
├── tools.py                  # Weather, calculator, search tools
├── prompts.py                # Prompt templates + runtime override mechanism
├── evaluation.py             # Native MLflow scorers + experiment judge registration
├── run_agent.py              # Single question execution
├── run_evaluation.py         # Batch evaluation with mlflow.genai.evaluate()
├── run_optimization_demo.py  # Prompt optimization demo (bad -> improve -> re-eval)
├── initialize_prompts.py     # One-time prompt registry setup
├── prompt_optimizer.py       # AI prompt optimization utilities
├── eval_dataset.json         # 15 test cases
├── requirements.txt          # Dependencies
├── .env                      # API keys (not in git)
└── GUIDE.md                  # Complete documentation
```

## Workflow
```
User Question
    |
Router Node (classifies: weather/math/search/general)
    |
Agent Node (uses tools if needed)
    |
Formatter Node (polishes response)
    |
Final Answer
```

## Full Documentation

See **[GUIDE.md](GUIDE.md)** for complete setup instructions, evaluation explained, prompt optimization, architecture deep-dive, and troubleshooting.

## Support

- Full documentation: [GUIDE.md](GUIDE.md)
- MLflow docs: https://mlflow.org/docs/latest/genai/
