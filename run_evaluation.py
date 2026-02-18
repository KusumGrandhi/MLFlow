"""
Full evaluation suite for the MLflow GenAI POC agent.

This script uses mlflow.genai.evaluate() with native scorers so that
per-row scores, judge traces, and aggregate metrics all appear in the
MLflow dashboard's Evaluation tab automatically.

Usage:
    python run_evaluation.py
    python run_evaluation.py --tracking-uri http://localhost:5000
    python run_evaluation.py --num-samples 5  # Evaluate subset for testing
"""

import mlflow
from mlflow.langchain.autolog import autolog as langchain_autolog
import argparse
import json
import os
from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv()

from agent import create_agent_graph, run_agent
from evaluation import get_default_scorers, register_scorers
from prompts import register_all_prompts


# ============================================================================
# MLFLOW SETUP
# ============================================================================

def setup_mlflow(tracking_uri: str = None, experiment_name: str = "GenAI_POC_Evaluation"):
    """Configure MLflow for evaluation.

    Args:
        tracking_uri: MLflow tracking server URI
        experiment_name: Name of the evaluation experiment
    """
    print(f"\n{'='*60}")
    print("MLFLOW SETUP FOR EVALUATION")
    print(f"{'='*60}")

    # Set tracking URI
    if tracking_uri:
        mlflow.set_tracking_uri(tracking_uri)
        print(f"Tracking URI: {tracking_uri}")
    else:
        db_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "mlflow.db")
        mlflow.set_tracking_uri(f"sqlite:///{db_path}")
        print(f"Tracking URI: sqlite:///{db_path}")

    # Set experiment
    mlflow.set_experiment(experiment_name)
    print(f"Experiment: {experiment_name}")

    # Enable autolog for automatic tracing
    print("\nEnabling autolog...")
    try:
        langchain_autolog(log_traces=True, silent=False)
        print("✓ LangChain and LangGraph autolog enabled")
    except Exception as e:
        print(f"Warning: Could not enable autolog: {e}")

    print(f"{'='*60}\n")


# ============================================================================
# PREDICT FUNCTION
# ============================================================================

# Initialise the graph once so it's reused across all predictions.
_graph = None


def _get_graph():
    global _graph
    if _graph is None:
        _graph = create_agent_graph()
    return _graph


def predict_fn(question: str) -> str:
    """Predict function compatible with mlflow.genai.evaluate().

    mlflow.genai.evaluate() unpacks the inputs dict as kwargs,
    so the parameter name must match the key in inputs.

    Args:
        question: The user question string.

    Returns:
        The agent's answer string.
    """
    result = run_agent(question, _get_graph())
    return result.get("answer", "No answer generated")


# ============================================================================
# MAIN EVALUATION FUNCTION
# ============================================================================

def load_evaluation_dataset(dataset_path: str, num_samples: int = None) -> list:
    """Load the evaluation dataset.

    Args:
        dataset_path: Path to eval_dataset.json
        num_samples: Optional limit on number of samples to evaluate

    Returns:
        List of dicts with inputs/expectations keys.
    """
    print(f"Loading evaluation dataset from: {dataset_path}")

    with open(dataset_path, "r") as f:
        data = json.load(f)

    if num_samples:
        data = data[:num_samples]
        print(f"✓ Loaded {len(data)} samples (limited to {num_samples})")
    else:
        print(f"✓ Loaded {len(data)} samples")

    return data


def run_mlflow_evaluation(eval_data: list, tracking_uri: str = None):
    """Run evaluation using mlflow.genai.evaluate().

    Args:
        eval_data: List of dicts with inputs/expectations keys.
        tracking_uri: Optional tracking URI for printing instructions.
    """
    print(f"\n{'='*60}")
    print("RUNNING MLFLOW GENAI EVALUATION")
    print(f"{'='*60}\n")

    scorers = get_default_scorers()
    print(f"Scorers: {[type(s).__name__ for s in scorers]}")
    print(f"Samples: {len(eval_data)}\n")

    results = mlflow.genai.evaluate(
        data=eval_data,
        predict_fn=predict_fn,
        scorers=scorers,
    )

    print(f"\n{'='*60}")
    print("EVALUATION COMPLETE")
    print(f"{'='*60}")
    print(f"Samples Evaluated: {len(eval_data)}")
    if hasattr(results, "metrics") and results.metrics:
        for key, value in results.metrics.items():
            print(f"  {key}: {value}")
    print(f"{'='*60}\n")

    return results


def main():
    """Main execution function."""
    parser = argparse.ArgumentParser(description="Run MLflow GenAI POC evaluation")
    parser.add_argument(
        "--tracking-uri",
        type=str,
        default=None,
        help="MLflow tracking URI",
    )
    parser.add_argument(
        "--dataset",
        type=str,
        default="eval_dataset.json",
        help="Path to evaluation dataset",
    )
    parser.add_argument(
        "--num-samples",
        type=int,
        default=None,
        help="Number of samples to evaluate (default: all)",
    )
    args = parser.parse_args()

    # Setup MLflow
    setup_mlflow(tracking_uri=args.tracking_uri)

    # Register prompts and judges within the experiment context so they
    # appear in the experiment-level Prompts and Judges tabs.
    register_all_prompts()
    register_scorers()

    # Load dataset
    eval_data = load_evaluation_dataset(args.dataset, args.num_samples)

    # Run evaluation
    run_mlflow_evaluation(eval_data, tracking_uri=args.tracking_uri)

    print("\n" + "=" * 60)
    print("VIEW RESULTS IN MLFLOW UI")
    print("=" * 60)
    if args.tracking_uri:
        print(f"Open: {args.tracking_uri}")
    else:
        print("Start MLflow UI with:")
        print("  mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5000")
        print("Then open: http://localhost:5000")
    print("\nNavigate to experiment: 'GenAI_POC_Evaluation'")
    print("Check the Evaluation tab for per-row scores and the Traces tab for judge traces")
    print("=" * 60 + "\n")


if __name__ == "__main__":
    main()
