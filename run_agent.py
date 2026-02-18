"""
Main execution script for the MLflow GenAI POC agent.

This script demonstrates:
1. MLflow automatic tracing with autolog()
2. Experiment and run management
3. Parameter and artifact logging
4. Prompt versioning
5. Complete observability of LangGraph + LangChain execution

Run this script to execute a single question through the agent and
view the complete trace in the MLflow UI.

Usage:
    python run_agent.py
    python run_agent.py --question "What's the weather in Seattle?"
    python run_agent.py --tracking-uri http://localhost:5000
"""

import mlflow
from mlflow.langchain.autolog import autolog as langchain_autolog
import argparse
import json
from datetime import datetime
import os
from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv()

from agent import create_agent_graph, run_agent


def setup_mlflow(tracking_uri: str = None, experiment_name: str = "GenAI_POC_LangGraph_Agent"):
    """Configure MLflow tracking and enable autolog.

    This function demonstrates MLflow setup for GenAI applications:
    1. Set tracking URI (local or remote)
    2. Create/set experiment
    3. Enable autolog for LangChain and LangGraph

    Args:
        tracking_uri: MLflow tracking server URI (default: ./mlruns)
        experiment_name: Name of the MLflow experiment
    """
    print(f"\n{'='*60}")
    print("MLFLOW SETUP")
    print(f"{'='*60}")

    # Set tracking URI
    if tracking_uri:
        mlflow.set_tracking_uri(tracking_uri)
        print(f"Tracking URI: {tracking_uri}")
    else:
        # Default to local SQLite database
        db_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "mlflow.db")
        mlflow.set_tracking_uri(f"sqlite:///{db_path}")
        print(f"Tracking URI: sqlite:///{db_path}")

    # Set experiment
    mlflow.set_experiment(experiment_name)
    print(f"Experiment: {experiment_name}")

    # Enable autolog for automatic tracing
    # This is the KEY feature - it automatically captures:
    # - All LLM calls (OpenAI, Anthropic, etc.)
    # - Tool invocations
    # - Graph node executions (both LangChain and LangGraph)
    # - Token usage and latencies
    # - Input/output data
    print("\nEnabling autolog for automatic tracing...")

    try:
        # Note: mlflow.langchain.autolog() handles BOTH LangChain AND LangGraph tracing
        langchain_autolog(log_traces=True, silent=False)
        print("✓ LangChain and LangGraph autolog enabled")
    except Exception as e:
        print(f"Warning: Could not enable autolog: {e}")

    print(f"{'='*60}\n")


def main():
    """Main execution function."""
    # Parse command line arguments
    parser = argparse.ArgumentParser(description="Run the MLflow GenAI POC agent")
    parser.add_argument(
        "--question",
        type=str,
        default="What's the weather in Seattle?",
        help="Question to ask the agent"
    )
    parser.add_argument(
        "--tracking-uri",
        type=str,
        default=None,
        help="MLflow tracking URI (default: local mlruns)"
    )
    parser.add_argument(
        "--run-name",
        type=str,
        default=None,
        help="Name for this MLflow run"
    )
    args = parser.parse_args()

    # Setup MLflow
    setup_mlflow(tracking_uri=args.tracking_uri)

    # Create the graph once (outside the run for efficiency)
    graph = create_agent_graph()

    # Generate run name
    run_name = args.run_name or f"agent_run_{datetime.now().strftime('%Y%m%d_%H%M%S')}"

    # Start MLflow run
    with mlflow.start_run(run_name=run_name) as run:
        print(f"\n{'='*60}")
        print("MLFLOW RUN STARTED")
        print(f"{'='*60}")
        print(f"Run ID: {run.info.run_id}")
        print(f"Run Name: {run_name}")
        print(f"{'='*60}\n")

        # Log parameters
        # This demonstrates parameter logging for reproducibility
        mlflow.log_param("llm_model", "gpt-4o-mini")
        mlflow.log_param("temperature", 0.0)
        mlflow.log_param("max_iterations", 5)
        mlflow.log_param("graph_nodes", "router,agent,formatter")
        print("✓ Logged parameters")

        # Note: Prompts are registered once via initialize_prompts.py
        # They are versioned only when explicitly updated, not on every run

        # Log input question
        mlflow.log_param("question", args.question)

        # Execute the agent
        # With autolog enabled, this will automatically create traces for:
        # - Each graph node execution
        # - Each LLM call within nodes
        # - Each tool invocation
        # - Token usage and latencies
        start_time = datetime.now()
        result = run_agent(args.question, graph)
        end_time = datetime.now()

        execution_time = (end_time - start_time).total_seconds()

        # Log metrics
        # This demonstrates metric logging for performance tracking
        mlflow.log_metric("execution_time_seconds", execution_time)
        mlflow.log_metric("num_tool_calls", len(result.get("tool_calls", [])))
        print(f"\n✓ Logged metrics")

        # Log outputs as artifacts
        # This demonstrates artifact logging for result preservation
        mlflow.log_text(result["answer"], "answer.txt")
        mlflow.log_dict(result, "full_state.json")

        # Create a summary artifact
        summary = {
            "question": args.question,
            "answer": result["answer"],
            "category": result.get("category"),
            "tool_calls": result.get("tool_calls", []),
            "execution_time": execution_time,
            "metadata": result.get("metadata", {})
        }
        mlflow.log_dict(summary, "run_summary.json")
        print(f"✓ Logged artifacts")

        # Print results
        print(f"\n{'='*60}")
        print("RESULTS")
        print(f"{'='*60}")
        print(f"Question: {args.question}")
        print(f"Category: {result.get('category')}")
        print(f"Tool Calls: {len(result.get('tool_calls', []))}")
        print(f"Execution Time: {execution_time:.2f}s")
        print(f"\nAnswer:\n{result['answer']}")
        print(f"{'='*60}\n")

        # Print MLflow UI instructions
        print(f"{'='*60}")
        print("VIEW IN MLFLOW UI")
        print(f"{'='*60}")
        if args.tracking_uri:
            print(f"Open: {args.tracking_uri}")
        else:
            print("Start MLflow UI with:")
            print(f"  mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5000")
            print("Then open: http://localhost:5000")
        print(f"\nNavigate to experiment: 'GenAI_POC_LangGraph_Agent'")
        print(f"Click on run: '{run_name}'")
        print(f"View the 'Traces' tab to see the complete execution trace")
        print(f"{'='*60}\n")

        return result


if __name__ == "__main__":
    # Example questions to try:
    # python run_agent.py --question "What's the weather in New York?"
    # python run_agent.py --question "Calculate 25 * 17 + 93"
    # python run_agent.py --question "Search for information about Python programming"
    # python run_agent.py --question "What is the capital of France?"

    main()
