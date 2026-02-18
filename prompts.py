"""
Prompt templates for the MLflow GenAI POC.

This module demonstrates MLflow's Prompt Registry and management capabilities:
- All prompts are registered using mlflow.genai.register_prompt()
- Prompts are versioned with Git-like commit messages
- Prompt templates use {{variable}} syntax for dynamic content
- Prompts can be loaded, compared, and evaluated using MLflow APIs

MLflow Prompt Registry enables:
1. Version tracking with immutable prompt versions
2. Side-by-side comparison with diff highlighting
3. Prompt evaluation across different models
4. Reproducibility with versioned prompts
5. Prompt Engineering UI for testing
"""

from langchain_core.prompts import ChatPromptTemplate, PromptTemplate
from typing import Dict, Any, Optional
import mlflow
import mlflow.genai


# ============================================================================
# RUNTIME PROMPT OVERRIDES
# ============================================================================

_prompt_overrides: Dict[str, Any] = {}


def set_prompt_override(name: str, prompt):
    """Override a prompt getter at runtime.

    Args:
        name: One of 'router', 'agent', or 'formatter'.
        prompt: The replacement value (ChatPromptTemplate or str, matching
                the return type of the corresponding getter).
    """
    _prompt_overrides[name] = prompt


def clear_prompt_overrides():
    """Remove all runtime prompt overrides, restoring defaults."""
    _prompt_overrides.clear()


# ============================================================================
# ROUTER NODE PROMPT
# ============================================================================

ROUTER_SYSTEM_PROMPT = """You are a routing assistant that classifies user questions into categories.

Analyze the user's question and determine which category it belongs to:
- "weather": Questions about weather conditions in specific locations
- "math": Questions requiring mathematical calculations
- "search": Questions requiring web search or general knowledge lookup
- "general": General conversation or questions that don't fit other categories

Respond with ONLY the category name, nothing else."""

def get_router_prompt() -> ChatPromptTemplate:
    """Get the router node prompt template.

    This prompt is used to classify incoming questions into categories.
    MLflow logs this prompt for version tracking.

    Returns:
        ChatPromptTemplate for the router node
    """
    override = _prompt_overrides.get("router")
    if override is not None:
        return override

    template = ChatPromptTemplate.from_messages([
        ("system", ROUTER_SYSTEM_PROMPT),
        ("human", "Question: {question}\n\nCategory:")
    ])

    return template


# ============================================================================
# AGENT NODE PROMPT
# ============================================================================

AGENT_SYSTEM_PROMPT = """You are a helpful assistant with access to tools.

You can help users with:
- Weather information (use weather_tool)
- Mathematical calculations (use calculator_tool)
- Web searches and general knowledge (use search_tool)

Use the appropriate tool to answer the user's question accurately.
If no tool is needed, answer directly using your knowledge.

Think step-by-step and use tools when appropriate."""

def get_agent_prompt() -> str:
    """Get the agent system prompt.

    This is used as the system message for the LangChain ReAct agent.
    The ReAct agent will combine this with tool descriptions automatically.

    Returns:
        System prompt string for the agent
    """
    override = _prompt_overrides.get("agent")
    if override is not None:
        return override

    return AGENT_SYSTEM_PROMPT


# ============================================================================
# FORMATTER NODE PROMPT
# ============================================================================

FORMATTER_SYSTEM_PROMPT = """You are a response formatter that creates user-friendly answers.

Take the raw agent output and format it into a clear, concise, and helpful response.

Guidelines:
- Keep the response natural and conversational
- Preserve all factual information from the agent output
- Add appropriate structure (e.g., bullet points for multiple items)
- Remove any internal reasoning or tool call details
- Ensure the answer directly addresses the user's question"""

def get_formatter_prompt() -> ChatPromptTemplate:
    """Get the formatter node prompt template.

    This prompt is used to post-process agent output into clean user responses.

    Returns:
        ChatPromptTemplate for the formatter node
    """
    override = _prompt_overrides.get("formatter")
    if override is not None:
        return override

    template = ChatPromptTemplate.from_messages([
        ("system", FORMATTER_SYSTEM_PROMPT),
        ("human", "User Question: {question}\n\nAgent Output: {agent_output}\n\nFormatted Response:")
    ])

    return template


# ============================================================================
# EVALUATION JUDGE PROMPT
# ============================================================================

JUDGE_SYSTEM_PROMPT = """You are an expert evaluator assessing the quality of AI assistant responses.

Evaluate the response based on these criteria:

1. **Correctness** (1-10): Is the answer factually correct and accurate?
   - 1-3: Incorrect or misleading
   - 4-6: Partially correct
   - 7-9: Mostly correct
   - 10: Completely correct

2. **Helpfulness** (1-10): Does the response fully address the user's question?
   - 1-3: Unhelpful or off-topic
   - 4-6: Partially helpful
   - 7-9: Very helpful
   - 10: Completely addresses the question

3. **Conciseness** (1-10): Is the response appropriately concise without sacrificing clarity?
   - 1-3: Too verbose or too brief
   - 4-6: Could be more concise
   - 7-9: Good balance
   - 10: Perfectly concise

Provide your evaluation in the following JSON format:
{{
    "correctness": <score>,
    "helpfulness": <score>,
    "conciseness": <score>,
    "reasoning": "<brief explanation of your scores>",
    "overall_score": <average of the three scores>
}}"""

def get_judge_prompt() -> ChatPromptTemplate:
    """Get the LLM-as-judge evaluation prompt template.

    This prompt is used to evaluate agent responses for quality.

    Returns:
        ChatPromptTemplate for the judge evaluator
    """
    template = ChatPromptTemplate.from_messages([
        ("system", JUDGE_SYSTEM_PROMPT),
        ("human", "Question: {question}\n\nResponse: {response}\n\nEvaluation:")
    ])

    return template


# ============================================================================
# PROMPT REGISTRY UTILITIES
# ============================================================================

def register_prompt_to_mlflow(
    name: str,
    template: str,
    commit_message: str = "Registered prompt",
    tags: Optional[Dict[str, str]] = None
):
    """Register a prompt template to MLflow Prompt Registry.

    This uses MLflow's Prompt Registry for proper prompt management:
    1. Version tracking with Git-like commits
    2. Immutable prompt versions for reproducibility
    3. Side-by-side comparison in UI
    4. Prompt evaluation capabilities

    Args:
        name: Unique name for the prompt
        template: Prompt template string (use {{variable}} for placeholders)
        commit_message: Description of this prompt version
        tags: Optional metadata tags for the prompt

    Returns:
        The registered prompt object
    """
    try:
        prompt = mlflow.genai.register_prompt(
            name=name,
            template=template,
            commit_message=commit_message,
            tags=tags or {}
        )
        print(f"✓ Registered prompt '{name}' (version {prompt.version}) to MLflow Prompt Registry")
        return prompt
    except Exception as e:
        print(f"Warning: Could not register prompt '{name}': {e}")
        return None


def register_all_prompts(force_update: bool = False):
    """Register all prompts used in the system to MLflow Prompt Registry.

    This function intelligently manages prompt versions:
    - Only creates new versions if the prompt content has changed
    - Reuses existing versions if content is identical
    - Set force_update=True to create new versions regardless

    Args:
        force_update: If True, creates new versions even if content is identical
    """
    prompts_to_register = {
        "router-prompt": {
            "template": ROUTER_SYSTEM_PROMPT + "\n\nQuestion: {{question}}\n\nCategory:",
            "commit_message": "Router prompt - classifies questions into categories",
            "tags": {"node": "router", "task": "classification"}
        },
        "agent-prompt": {
            "template": AGENT_SYSTEM_PROMPT,
            "commit_message": "Agent system prompt - provides tool usage instructions",
            "tags": {"node": "agent", "task": "tool-usage"}
        },
        "formatter-prompt": {
            "template": FORMATTER_SYSTEM_PROMPT + "\n\nUser Question: {{question}}\n\nAgent Output: {{agent_output}}\n\nFormatted Response:",
            "commit_message": "Formatter prompt - post-processes agent responses",
            "tags": {"node": "formatter", "task": "formatting"}
        },
    }

    registered_prompts = {}
    for name, config in prompts_to_register.items():
        # Try to load existing prompt by finding its latest version
        try:
            latest_version = get_latest_prompt_version(name)
            if latest_version is not None:
                existing = mlflow.genai.load_prompt(f"prompts:/{name}/{latest_version}")

                # Compare content - only register new version if changed
                if not force_update and existing.template.strip() == config["template"].strip():
                    print(f"✓ Using existing prompt '{name}' (version {existing.version})")
                    registered_prompts[name] = existing
                    continue
                else:
                    # Content changed, create new version
                    print(f"⚠ Prompt '{name}' content changed, creating new version...")
            else:
                print(f"→ Registering new prompt '{name}'...")

        except Exception as e:
            # Prompt doesn't exist, register it for the first time
            print(f"→ Registering new prompt '{name}'...")

        # Register new version
        prompt = register_prompt_to_mlflow(
            name=name,
            template=config["template"],
            commit_message=config["commit_message"] if name not in registered_prompts else "Updated prompt content",
            tags=config["tags"]
        )
        if prompt:
            registered_prompts[name] = prompt

    print(f"✓ Prompt Registry ready with {len(registered_prompts)} prompts")
    return registered_prompts


def get_latest_prompt_version(name: str) -> Optional[int]:
    """Get the latest version number for a prompt.

    Args:
        name: Name of the prompt

    Returns:
        Latest version number or None if prompt doesn't exist
    """
    try:
        all_prompts = mlflow.genai.search_prompts(filter_string=f"name='{name}'")
        if not all_prompts:
            return None
        # Walk versions upward to find the highest one
        version = 1
        while True:
            try:
                mlflow.genai.load_prompt(f"prompts:/{name}/{version + 1}")
                version += 1
            except Exception:
                break
        return version
    except Exception:
        return None


def load_prompt(name: str, version: Optional[int] = None):
    """Load a prompt from MLflow Prompt Registry.

    Args:
        name: Name of the prompt
        version: Version number, or None for latest

    Returns:
        Prompt object with .format() method to fill variables
    """
    try:
        if version is None:
            version = get_latest_prompt_version(name)
            if version is None:
                print(f"Warning: Prompt '{name}' not found in registry")
                return None

        prompt = mlflow.genai.load_prompt(f"prompts:/{name}/{version}")
        return prompt
    except Exception as e:
        print(f"Warning: Could not load prompt '{name}' (version={version}): {e}")
        return None


# Export commonly used prompts
__all__ = [
    'get_router_prompt',
    'get_agent_prompt',
    'get_formatter_prompt',
    'get_judge_prompt',
    'register_all_prompts',
    'register_prompt_to_mlflow',
    'load_prompt',
    'set_prompt_override',
    'clear_prompt_overrides',
]
