"""
One-time script to initialize prompts in MLflow Prompt Registry.

Run this ONCE to register all prompts. After that, runs will use
existing prompts without creating new versions (unless you update them).

Usage:
    python initialize_prompts.py           # Register prompts
    python initialize_prompts.py --update  # Force update all prompts
"""

import argparse
import os
import mlflow
from dotenv import load_dotenv
load_dotenv()

# Set tracking URI to SQLite before any mlflow.genai calls
db_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "mlflow.db")
mlflow.set_tracking_uri(f"sqlite:///{db_path}")

# Set the default experiment so prompts are linked to it in the
# experiment-level "Prompts & versions" tab.
mlflow.set_experiment("GenAI_POC_Evaluation")

from prompts import register_all_prompts


def main():
    parser = argparse.ArgumentParser(description="Initialize MLflow Prompt Registry")
    parser.add_argument(
        "--update",
        action="store_true",
        help="Force create new versions even if prompts haven't changed"
    )
    args = parser.parse_args()

    print("="*60)
    print("INITIALIZING MLFLOW PROMPT REGISTRY")
    print("="*60)

    if args.update:
        print("\n⚠️  Force update mode: Creating new versions...")
    else:
        print("\n→ Registering prompts (skipping if already exist)...")

    register_all_prompts(force_update=args.update)

    print("\n" + "="*60)
    print("✅ INITIALIZATION COMPLETE")
    print("="*60)
    print("\nPrompts are now in the MLflow Prompt Registry.")
    print("View them in MLflow UI → 'Prompts' tab")
    print("\nTo update prompts:")
    print("  1. Edit prompts.py")
    print("  2. Run: python initialize_prompts.py --update")


if __name__ == "__main__":
    main()
