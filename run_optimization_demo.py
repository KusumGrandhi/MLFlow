"""
Prompt Optimization Demo using MLflow's native optimize_prompts() API.

Demonstrates the full optimize loop:
  Phase 1: Register bad formatter prompt, evaluate baseline
  Phase 2: mlflow.genai.optimize_prompts() auto-improves the prompt
  Phase 3: Evaluate the optimized prompt, compare results

Usage:
    python run_optimization_demo.py
"""

import json
import os
import textwrap

import mlflow
import mlflow.genai
from mlflow.genai.optimize import MetaPromptOptimizer
from mlflow.langchain.autolog import autolog as langchain_autolog
from langchain_core.prompts import ChatPromptTemplate
from dotenv import load_dotenv

load_dotenv()

from agent import create_agent_graph, run_agent
from evaluation import get_default_scorers, register_scorers
from prompts import (
    set_prompt_override,
    clear_prompt_overrides,
    register_prompt_to_mlflow,
    register_all_prompts,
)

# ============================================================================
# CONSTANTS
# ============================================================================

EXPERIMENT_NAME = "Prompt_Optimization_Demo"
PROMPT_NAME = "experiment-formatter-prompt"
NUM_SAMPLES = 5

BAD_FORMATTER_TEMPLATE = textwrap.dedent("""\
    Respond with ONLY a single word. No explanations, no details, no context.
    Just pick one word that vaguely relates to the topic and respond with that single word only.

    User Question: {{question}}

    Agent Output: {{agent_output}}

    Formatted Response:""")


# ============================================================================
# HELPERS
# ============================================================================

def setup_mlflow():
    """Configure MLflow tracking and autolog."""
    db_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "mlflow.db")
    mlflow.set_tracking_uri(f"sqlite:///{db_path}")
    mlflow.set_experiment(EXPERIMENT_NAME)
    langchain_autolog(log_traces=True, silent=True)
    print(f"MLflow experiment: {EXPERIMENT_NAME}")


def load_eval_data() -> list:
    """Load the first NUM_SAMPLES entries from the eval dataset."""
    dataset_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "eval_dataset.json")
    with open(dataset_path) as f:
        data = json.load(f)
    return data[:NUM_SAMPLES]


# ============================================================================
# PREDICT FUNCTION
# ============================================================================

_graph = None
# Controls which prompt version predict_fn loads from the registry.
_prompt_version = 1


def _get_graph():
    global _graph
    if _graph is None:
        _graph = create_agent_graph()
    return _graph


def _apply_loaded_prompt(loaded_prompt):
    """Parse a loaded MLflow prompt and set it as the formatter override."""
    # The template is: "<system instructions>\n\nUser Question: {{question}}\n..."
    # Split to extract just the system instructions.
    system_text = loaded_prompt.template.split("\n\nUser Question: {{question}}")[0]

    override = ChatPromptTemplate.from_messages([
        ("system", system_text),
        ("human",
         "User Question: {question}\n\n"
         "Agent Output: {agent_output}\n\n"
         "Formatted Response:"),
    ])
    set_prompt_override("formatter", override)


def predict_fn(question: str) -> str:
    """Predict function for both evaluate() and optimize_prompts().

    Calls mlflow.genai.load_prompt() so that optimize_prompts() can
    intercept and inject candidate prompts during optimization.
    """
    loaded = mlflow.genai.load_prompt(f"prompts:/{PROMPT_NAME}/{_prompt_version}")
    _apply_loaded_prompt(loaded)

    result = run_agent(question, _get_graph())
    return result.get("answer", "No answer generated")


def extract_metrics(results) -> dict:
    """Pull aggregate metrics from an evaluation result."""
    if hasattr(results, "metrics") and results.metrics:
        return dict(results.metrics)
    return {}


# ============================================================================
# MAIN
# ============================================================================

def main():
    global _prompt_version

    setup_mlflow()

    # Register base prompts and judges so they appear in the experiment.
    register_all_prompts()
    register_scorers()

    eval_data = load_eval_data()
    scorers = get_default_scorers()

    print(f"\n{'='*60}")
    print("PROMPT OPTIMIZATION DEMO (mlflow.genai.optimize_prompts)")
    print(f"{'='*60}")
    print(f"Samples: {NUM_SAMPLES}")
    print(f"Prompt name: {PROMPT_NAME}\n")

    # ------------------------------------------------------------------
    # Phase 1: Register bad prompt and evaluate baseline
    # ------------------------------------------------------------------
    print(f"\n{'='*60}")
    print("PHASE 1: Evaluating BAD formatter prompt (baseline)")
    print(f"{'='*60}\n")

    bad_prompt = register_prompt_to_mlflow(
        name=PROMPT_NAME,
        template=BAD_FORMATTER_TEMPLATE,
        commit_message="Bad formatter prompt — single word only (optimization demo baseline)",
        tags={"experiment": EXPERIMENT_NAME, "iteration": "1", "quality": "bad"},
    )

    _prompt_version = bad_prompt.version

    with mlflow.start_run(run_name="baseline_bad_prompt"):
        mlflow.log_params({
            "prompt_name": PROMPT_NAME,
            "prompt_version": bad_prompt.version,
            "phase": "baseline",
        })

        baseline_results = mlflow.genai.evaluate(
            data=eval_data,
            predict_fn=predict_fn,
            scorers=scorers,
        )

    metrics_v1 = extract_metrics(baseline_results)
    print(f"\nBaseline metrics: {json.dumps(metrics_v1, indent=2)}")

    # ------------------------------------------------------------------
    # Phase 2: Optimize with mlflow.genai.optimize_prompts()
    # ------------------------------------------------------------------
    print(f"\n{'='*60}")
    print("PHASE 2: Running mlflow.genai.optimize_prompts()")
    print(f"{'='*60}\n")

    opt_result = mlflow.genai.optimize_prompts(
        predict_fn=predict_fn,
        train_data=eval_data,
        prompt_uris=[bad_prompt.uri],
        optimizer=MetaPromptOptimizer(reflection_model="openai:/gpt-4o"),
        scorers=scorers,
    )

    optimized = opt_result.optimized_prompts[0]
    print(f"\nOptimized prompt registered as: {optimized.uri}")
    print(f"Template:\n{optimized.template}\n")

    # ------------------------------------------------------------------
    # Phase 3: Evaluate the optimized prompt
    # ------------------------------------------------------------------
    print(f"\n{'='*60}")
    print("PHASE 3: Evaluating OPTIMIZED formatter prompt")
    print(f"{'='*60}\n")

    _prompt_version = optimized.version

    with mlflow.start_run(run_name="optimized_prompt"):
        mlflow.log_params({
            "prompt_name": PROMPT_NAME,
            "prompt_version": optimized.version,
            "phase": "optimized",
        })

        optimized_results = mlflow.genai.evaluate(
            data=eval_data,
            predict_fn=predict_fn,
            scorers=scorers,
        )

    metrics_v2 = extract_metrics(optimized_results)
    print(f"\nOptimized metrics: {json.dumps(metrics_v2, indent=2)}")

    # ------------------------------------------------------------------
    # Phase 4: Cleanup & comparison
    # ------------------------------------------------------------------
    clear_prompt_overrides()

    print(f"\n{'='*60}")
    print("RESULTS COMPARISON")
    print(f"{'='*60}")
    print(f"{'Metric':<40} {'Baseline':>10} {'Optimized':>14}")
    print("-" * 66)

    all_keys = sorted(set(list(metrics_v1.keys()) + list(metrics_v2.keys())))
    for key in all_keys:
        v1 = metrics_v1.get(key, "N/A")
        v2 = metrics_v2.get(key, "N/A")
        v1_str = f"{v1:.3f}" if isinstance(v1, (int, float)) else str(v1)
        v2_str = f"{v2:.3f}" if isinstance(v2, (int, float)) else str(v2)
        print(f"{key:<40} {v1_str:>10} {v2_str:>14}")

    print(f"\n{'='*60}")
    print("VIEW RESULTS IN MLFLOW UI")
    print(f"{'='*60}")
    print("Start the UI:")
    print("  mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5002")
    print("Then open: http://localhost:5002")
    print(f"\nExperiment: {EXPERIMENT_NAME}")
    print(f"Prompts tab: {PROMPT_NAME} (baseline + optimized versions)")
    print("Compare the two evaluation runs side-by-side.")
    print(f"{'='*60}\n")


if __name__ == "__main__":
    main()
