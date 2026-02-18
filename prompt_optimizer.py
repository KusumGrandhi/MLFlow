"""
Automatic Prompt Optimization based on MLflow Evaluations.

This module uses evaluation results to:
1. Detect underperforming prompts
2. Generate improved versions using LLM
3. Register new versions to MLflow Prompt Registry
4. Trigger re-evaluation to validate improvements
"""

from typing import Dict, List, Optional, Any
import os
import mlflow
import mlflow.genai
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from dotenv import load_dotenv

load_dotenv()

# Set tracking URI to SQLite
db_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "mlflow.db")
mlflow.set_tracking_uri(f"sqlite:///{db_path}")


def _get_latest_prompt_version(name: str) -> int:
    """Find the latest version number for a prompt by walking versions."""
    version = 1
    while True:
        try:
            mlflow.genai.load_prompt(f"prompts:/{name}/{version + 1}")
            version += 1
        except Exception:
            break
    return version


class PromptOptimizer:
    """Automatically optimize prompts based on evaluation feedback."""

    def __init__(
        self,
        optimizer_model: str = "gpt-4o",
        threshold_correctness: float = 0.7,
        threshold_helpfulness: float = 0.7
    ):
        """Initialize the prompt optimizer.

        Args:
            optimizer_model: LLM to use for generating improved prompts
            threshold_correctness: Minimum acceptable correctness score (0.0-1.0)
            threshold_helpfulness: Minimum acceptable helpfulness score (0.0-1.0)
        """
        self.llm = ChatOpenAI(model=optimizer_model, temperature=0.7)
        self.threshold_correctness = threshold_correctness
        self.threshold_helpfulness = threshold_helpfulness

    def analyze_evaluation_results(
        self,
        experiment_name: str = "GenAI_POC_Evaluation"
    ) -> Dict[str, Any]:
        """Analyze recent evaluation runs to identify issues.

        Args:
            experiment_name: MLflow experiment to analyze

        Returns:
            Dictionary with analysis results
        """
        print(f"\n{'='*60}")
        print("ANALYZING EVALUATION RESULTS")
        print(f"{'='*60}")

        # Get experiment
        experiment = mlflow.get_experiment_by_name(experiment_name)
        if not experiment:
            print(f"❌ Experiment '{experiment_name}' not found")
            return {"needs_optimization": False}

        # Get latest run
        runs = mlflow.search_runs(
            experiment_ids=[experiment.experiment_id],
            order_by=["start_time DESC"],
            max_results=1
        )

        if runs.empty:
            print("❌ No evaluation runs found")
            return {"needs_optimization": False}

        latest_run = runs.iloc[0]

        # Extract metrics (native scorer names from mlflow.genai.evaluate)
        avg_correctness = latest_run.get("metrics.correctness/mean", 10.0)
        avg_helpfulness = latest_run.get("metrics.relevance_to_query/mean", 10.0)
        avg_conciseness = latest_run.get("metrics.conciseness/mean", 10.0)

        print(f"\nLatest Evaluation (Run: {latest_run['run_id'][:8]}...):")
        print(f"  Correctness:  {avg_correctness:.2f}")
        print(f"  Helpfulness:  {avg_helpfulness:.2f}")
        print(f"  Conciseness:  {avg_conciseness:.2f}")

        # Determine if optimization is needed
        needs_optimization = (
            avg_correctness < self.threshold_correctness or
            avg_helpfulness < self.threshold_helpfulness
        )

        issues = []
        if avg_correctness < self.threshold_correctness:
            issues.append(f"Low correctness ({avg_correctness:.2f} < {self.threshold_correctness})")
        if avg_helpfulness < self.threshold_helpfulness:
            issues.append(f"Low helpfulness ({avg_helpfulness:.2f} < {self.threshold_helpfulness})")

        if needs_optimization:
            print(f"\n⚠️  OPTIMIZATION NEEDED:")
            for issue in issues:
                print(f"   - {issue}")
        else:
            print(f"\n✅ Performance meets thresholds - no optimization needed")

        return {
            "needs_optimization": needs_optimization,
            "avg_correctness": avg_correctness,
            "avg_helpfulness": avg_helpfulness,
            "avg_conciseness": avg_conciseness,
            "issues": issues,
            "run_id": latest_run["run_id"]
        }

    def generate_improved_prompt(
        self,
        prompt_name: str,
        current_prompt: str,
        issues: List[str],
        evaluation_feedback: Optional[str] = None
    ) -> str:
        """Generate an improved version of a prompt using LLM.

        Args:
            prompt_name: Name of the prompt to improve
            current_prompt: Current prompt text
            issues: List of identified issues
            evaluation_feedback: Optional specific feedback from evaluations

        Returns:
            Improved prompt text
        """
        print(f"\n{'='*60}")
        print(f"GENERATING IMPROVED PROMPT: {prompt_name}")
        print(f"{'='*60}")

        improvement_prompt = ChatPromptTemplate.from_messages([
            ("system", """You are an expert prompt engineer. Your task is to improve prompts
based on performance issues identified through evaluation.

Guidelines for improvement:
1. Keep the core intent and structure
2. Make instructions more precise and clear
3. Add relevant constraints or examples if needed
4. Fix issues that lead to incorrect or unhelpful responses
5. Maintain compatibility with the system (keep variable placeholders)
6. Return ONLY the improved prompt text, no explanation"""),
            ("human", """Current Prompt:
{current_prompt}

Identified Issues:
{issues}

Evaluation Feedback:
{feedback}

Please generate an improved version of this prompt that addresses the issues while maintaining its purpose.""")
        ])

        chain = improvement_prompt | self.llm

        result = chain.invoke({
            "current_prompt": current_prompt,
            "issues": "\n".join(f"- {issue}" for issue in issues),
            "feedback": evaluation_feedback or "No specific feedback available"
        })

        improved_prompt = result.content.strip()

        print(f"\n✨ Generated improved prompt:")
        print(f"{improved_prompt[:200]}...")

        return improved_prompt

    def optimize_prompts(
        self,
        auto_update: bool = False,
        experiment_name: str = "GenAI_POC_Evaluation"
    ) -> Dict[str, Any]:
        """Main optimization workflow.

        Args:
            auto_update: If True, automatically register improved prompts
            experiment_name: MLflow experiment to analyze

        Returns:
            Dictionary with optimization results
        """
        # Analyze evaluation results
        analysis = self.analyze_evaluation_results(experiment_name)

        if not analysis["needs_optimization"]:
            return {
                "optimized": False,
                "reason": "Performance meets thresholds",
                "analysis": analysis
            }

        print(f"\n{'='*60}")
        print("PROMPT OPTIMIZATION WORKFLOW")
        print(f"{'='*60}")

        # For this POC, we'll focus on the main prompts
        prompts_to_optimize = ["router-prompt", "agent-prompt", "formatter-prompt"]

        improvements = {}

        for prompt_name in prompts_to_optimize:
            try:
                # Load current prompt (latest version)
                latest_ver = _get_latest_prompt_version(prompt_name)
                current = mlflow.genai.load_prompt(f"prompts:/{prompt_name}/{latest_ver}")

                # Generate improved version
                improved_text = self.generate_improved_prompt(
                    prompt_name=prompt_name,
                    current_prompt=current.template,
                    issues=analysis["issues"],
                    evaluation_feedback=f"Correctness: {analysis['avg_correctness']:.2f}, Helpfulness: {analysis['avg_helpfulness']:.2f}"
                )

                improvements[prompt_name] = {
                    "current_version": current.version,
                    "current_template": current.template,
                    "improved_template": improved_text
                }

                # Auto-register if enabled
                if auto_update:
                    print(f"\n📝 Auto-registering improved '{prompt_name}'...")
                    mlflow.genai.register_prompt(
                        name=prompt_name,
                        template=improved_text,
                        commit_message=f"Auto-optimized based on evaluation (issues: {', '.join(analysis['issues'])})",
                        tags={"auto_optimized": "true", "source_run": analysis["run_id"]}
                    )
                    print(f"✅ Registered new version of '{prompt_name}'")

            except Exception as e:
                print(f"⚠️  Could not optimize '{prompt_name}': {e}")
                continue

        if not auto_update:
            print(f"\n{'='*60}")
            print("OPTIMIZATION SUGGESTIONS READY")
            print(f"{'='*60}")
            print(f"Found {len(improvements)} prompts that could be improved.")
            print(f"Review the suggestions and run with auto_update=True to apply them.")

        return {
            "optimized": auto_update,
            "improvements": improvements,
            "analysis": analysis
        }


def suggest_improvements(threshold_correctness: float = 0.7, threshold_helpfulness: float = 0.7):
    """Analyze evaluations and suggest prompt improvements (non-destructive).

    Args:
        threshold_correctness: Minimum acceptable correctness score (0.0-1.0)
        threshold_helpfulness: Minimum acceptable helpfulness score (0.0-1.0)
    """
    optimizer = PromptOptimizer(
        threshold_correctness=threshold_correctness,
        threshold_helpfulness=threshold_helpfulness
    )

    results = optimizer.optimize_prompts(auto_update=False)

    if results["optimized"] is False and "reason" in results:
        print(f"\n✅ {results['reason']}")
        return

    print(f"\n{'='*60}")
    print("REVIEW SUGGESTIONS")
    print(f"{'='*60}")

    for prompt_name, improvement in results["improvements"].items():
        print(f"\n📋 {prompt_name}:")
        print(f"   Current (v{improvement['current_version']}): {improvement['current_template'][:100]}...")
        print(f"   Suggested: {improvement['improved_template'][:100]}...")

    print(f"\n💡 To apply improvements, run:")
    print(f"   from prompt_optimizer import auto_optimize_prompts")
    print(f"   auto_optimize_prompts()")


def auto_optimize_prompts(threshold_correctness: float = 0.7, threshold_helpfulness: float = 0.7):
    """Automatically optimize prompts based on evaluation results.

    Args:
        threshold_correctness: Minimum acceptable correctness score (0.0-1.0)
        threshold_helpfulness: Minimum acceptable helpfulness score (0.0-1.0)
    """
    optimizer = PromptOptimizer(
        threshold_correctness=threshold_correctness,
        threshold_helpfulness=threshold_helpfulness
    )

    results = optimizer.optimize_prompts(auto_update=True)

    if results["optimized"]:
        print(f"\n{'='*60}")
        print("✅ OPTIMIZATION COMPLETE")
        print(f"{'='*60}")
        print(f"Improved {len(results['improvements'])} prompts")
        print(f"\n🔄 Next steps:")
        print(f"   1. Review new prompt versions in MLflow UI (Prompts tab)")
        print(f"   2. Run evaluation to validate improvements:")
        print(f"      python run_evaluation.py --num-samples 5")
        print(f"   3. Compare results in MLflow UI")
    else:
        print(f"\n✅ No optimization performed - {results['reason']}")


if __name__ == "__main__":
    # Example usage
    print("Analyzing evaluations and suggesting improvements...")
    suggest_improvements()
