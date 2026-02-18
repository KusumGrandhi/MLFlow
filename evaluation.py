"""
Evaluation module for MLflow GenAI POC.

This module provides native MLflow GenAI scorers for agent evaluation.
Uses mlflow.genai.scorers (Correctness, RelevanceToQuery, Guidelines)
so that all scores appear in the MLflow Evaluation tab automatically.

Scorers can be:
- Passed to mlflow.genai.evaluate() for one-off evaluation runs
- Registered to an experiment via register_scorers() so they appear
  in the experiment-level "Judges" tab
"""

from mlflow.genai.scorers import Correctness, RelevanceToQuery, Guidelines


def get_default_scorers():
    """Return the list of native MLflow scorers used for evaluation.

    Returns:
        List of scorer instances for use with mlflow.genai.evaluate().
    """
    return [
        Correctness(),
        RelevanceToQuery(),
        Guidelines(
            name="conciseness",
            guidelines=[
                "The response should be concise and to the point.",
                "Avoid unnecessary filler, repetition, or overly verbose explanations.",
                "Provide the answer directly without excessive preamble.",
            ],
        ),
    ]


def register_scorers():
    """Register default scorers with the active experiment.

    This makes them visible in the experiment's Judges tab and
    available for online/continuous evaluation of production traces.

    Must be called after mlflow.set_experiment().
    """
    scorers = get_default_scorers()
    for scorer in scorers:
        try:
            registered = scorer.register()
            print(f"✓ Registered judge '{registered.name}' to experiment")
        except Exception as e:
            print(f"Warning: Could not register scorer: {e}")


__all__ = [
    "get_default_scorers",
    "register_scorers",
]
