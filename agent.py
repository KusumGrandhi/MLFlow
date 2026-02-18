"""
LangGraph + LangChain Agent Implementation for MLflow GenAI POC.

This module demonstrates the integration of:
1. LangGraph for orchestration (3-node workflow)
2. LangChain ReAct agent for tool-based reasoning
3. MLflow automatic tracing for observability

Architecture:
    START → Router Node → Agent Node → Formatter Node → END

Each node is automatically traced by MLflow, showing:
- Span creation for each node
- LLM calls with token usage
- Tool invocations and results
- State transitions
"""

from typing import TypedDict, Optional, List, Dict, Any
from langgraph.graph import StateGraph, END
from langchain_openai import ChatOpenAI
from langchain_classic.agents import create_react_agent, AgentExecutor
from langchain_core.prompts import PromptTemplate
import mlflow

from tools import ALL_TOOLS
from prompts import get_router_prompt, get_agent_prompt, get_formatter_prompt


# ============================================================================
# STATE DEFINITION
# ============================================================================

class AgentState(TypedDict):
    """State object that flows through the LangGraph.

    This state is passed between nodes and tracks the complete conversation flow.
    MLflow automatically traces state transitions between nodes.
    """
    question: str                           # Original user question
    category: Optional[str]                 # Classified category from router
    agent_output: Optional[str]             # Raw output from agent node
    answer: Optional[str]                   # Final formatted answer
    tool_calls: Optional[List[Dict]]        # List of tool invocations
    metadata: Optional[Dict[str, Any]]      # Additional metadata for tracking


# ============================================================================
# NODE 1: ROUTER
# ============================================================================

@mlflow.trace(name="router_node", span_type="CHAIN")
def router_node(state: AgentState) -> AgentState:
    """Router node that classifies the user question into a category.

    This node uses an LLM with structured output to categorize questions.
    MLflow traces:
    - LLM call to classify the question
    - Input/output tokens
    - Classification decision

    Args:
        state: Current agent state with question

    Returns:
        Updated state with category field populated
    """
    print(f"\n{'='*60}")
    print("ROUTER NODE")
    print(f"{'='*60}")

    question = state["question"]
    print(f"Question: {question}")

    # Initialize LLM for routing
    llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)

    # Get router prompt
    router_prompt = get_router_prompt()

    # Create chain
    chain = router_prompt | llm

    # Classify question
    response = chain.invoke({"question": question})
    category = response.content.strip().lower()

    # Validate category
    valid_categories = ["weather", "math", "search", "general"]
    if category not in valid_categories:
        category = "general"

    print(f"Category: {category}")

    # Update state
    state["category"] = category
    if state.get("metadata") is None:
        state["metadata"] = {}
    state["metadata"]["router_decision"] = category

    return state


# ============================================================================
# NODE 2: AGENT (LangChain ReAct Agent)
# ============================================================================

@mlflow.trace(name="agent_node", span_type="AGENT")
def agent_node(state: AgentState) -> AgentState:
    """Agent node that executes a LangChain ReAct agent with tools.

    This node demonstrates:
    - LangChain ReAct agent integration within LangGraph
    - Tool usage (weather, calculator, search)
    - Multi-step reasoning

    MLflow automatically traces:
    - Each agent iteration
    - Tool calls and results
    - LLM reasoning steps
    - Token usage across all calls

    Args:
        state: Current agent state with question and category

    Returns:
        Updated state with agent_output and tool_calls
    """
    print(f"\n{'='*60}")
    print("AGENT NODE")
    print(f"{'='*60}")

    question = state["question"]
    category = state.get("category", "general")
    print(f"Question: {question}")
    print(f"Category: {category}")

    # Initialize LLM for agent
    llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)

    # Create ReAct agent prompt
    # The ReAct prompt template expects {tools}, {tool_names}, {agent_scratchpad}, and {input}
    react_prompt = PromptTemplate.from_template(
        get_agent_prompt() + """

You have access to the following tools:
{tools}

Use the following format:

Question: the input question you must answer
Thought: you should always think about what to do
Action: the action to take, should be one of [{tool_names}]
Action Input: the input to the action
Observation: the result of the action
... (this Thought/Action/Action Input/Observation can repeat N times)
Thought: I now know the final answer
Final Answer: the final answer to the original input question

Begin!

Question: {input}
Thought:{agent_scratchpad}"""
    )

    # Create ReAct agent
    agent = create_react_agent(
        llm=llm,
        tools=ALL_TOOLS,
        prompt=react_prompt
    )

    # Create agent executor
    agent_executor = AgentExecutor(
        agent=agent,
        tools=ALL_TOOLS,
        verbose=True,
        handle_parsing_errors=True,
        max_iterations=5,
        return_intermediate_steps=True
    )

    # Execute agent
    try:
        result = agent_executor.invoke({"input": question})
        agent_output = result.get("output", "I apologize, but I couldn't generate a response.")

        # Extract tool calls if available
        tool_calls = []
        if "intermediate_steps" in result:
            for step in result["intermediate_steps"]:
                if len(step) >= 2:
                    action, observation = step[0], step[1]
                    tool_calls.append({
                        "tool": action.tool,
                        "input": action.tool_input,
                        "output": str(observation)
                    })

        print(f"\nAgent Output: {agent_output}")
        print(f"Tool Calls: {len(tool_calls)}")

        # Update state
        state["agent_output"] = agent_output
        state["tool_calls"] = tool_calls
        if state.get("metadata") is None:
            state["metadata"] = {}
        state["metadata"]["num_tool_calls"] = len(tool_calls)

    except Exception as e:
        print(f"Error in agent execution: {e}")
        state["agent_output"] = f"I encountered an error: {str(e)}"
        state["tool_calls"] = []

    return state


# ============================================================================
# NODE 3: FORMATTER
# ============================================================================

@mlflow.trace(name="formatter_node", span_type="CHAIN")
def formatter_node(state: AgentState) -> AgentState:
    """Formatter node that post-processes agent output into user-friendly response.

    This node:
    - Takes raw agent output
    - Formats it for end-user consumption
    - Removes internal reasoning details
    - Adds appropriate structure

    MLflow traces:
    - LLM call for formatting
    - Input/output comparison

    Args:
        state: Current agent state with agent_output

    Returns:
        Updated state with final answer
    """
    print(f"\n{'='*60}")
    print("FORMATTER NODE")
    print(f"{'='*60}")

    question = state["question"]
    agent_output = state.get("agent_output", "")

    print(f"Formatting response...")

    # Initialize LLM for formatting
    llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)

    # Get formatter prompt
    formatter_prompt = get_formatter_prompt()

    # Create chain
    chain = formatter_prompt | llm

    # Format response
    try:
        response = chain.invoke({
            "question": question,
            "agent_output": agent_output
        })
        final_answer = response.content.strip()
    except Exception as e:
        print(f"Error in formatting: {e}")
        # Fallback to agent output
        final_answer = agent_output

    print(f"\nFinal Answer: {final_answer}")

    # Update state
    state["answer"] = final_answer

    return state


# ============================================================================
# GRAPH CONSTRUCTION
# ============================================================================

def create_agent_graph() -> StateGraph:
    """Create and compile the LangGraph workflow.

    This function builds a 3-node graph:
    1. Router: Classifies the question
    2. Agent: Executes ReAct agent with tools
    3. Formatter: Post-processes the response

    The graph is automatically traced by MLflow when autolog is enabled.

    Returns:
        Compiled StateGraph ready for execution
    """
    print("Building LangGraph workflow...")

    # Initialize graph
    workflow = StateGraph(AgentState)

    # Add nodes
    workflow.add_node("router", router_node)
    workflow.add_node("agent", agent_node)
    workflow.add_node("formatter", formatter_node)

    # Set entry point
    workflow.set_entry_point("router")

    # Add edges (linear flow)
    workflow.add_edge("router", "agent")
    workflow.add_edge("agent", "formatter")
    workflow.add_edge("formatter", END)

    # Compile graph
    graph = workflow.compile()

    print("✓ LangGraph workflow created")
    print("  Nodes: router → agent → formatter")

    return graph


# ============================================================================
# MAIN EXECUTION FUNCTION
# ============================================================================

@mlflow.trace(name="langgraph_agent_session", span_type="AGENT")
def run_agent(question: str, graph: Optional[StateGraph] = None) -> Dict[str, Any]:
    """Run the agent graph with a question.

    This is the main entry point for executing the agent.
    When called within an MLflow run with autolog enabled, it will:
    - Create a session-level trace that groups all node traces
    - Trace all nodes (Router → Agent → Formatter)
    - Trace all LLM calls
    - Trace all tool invocations
    - Capture token usage
    - Record latencies

    Args:
        question: User question to process
        graph: Optional pre-compiled graph (creates new one if not provided)

    Returns:
        Final state dictionary with answer and metadata
    """
    # Generate unique session ID for this graph execution
    # All traces within this run will be grouped under this session
    import uuid
    session_id = str(uuid.uuid4())

    # Set session metadata to group all traces from this execution
    mlflow.update_current_trace(
        metadata={
            "mlflow.trace.session": session_id,
        }
    )
    print(f"Session ID: {session_id}")

    if graph is None:
        graph = create_agent_graph()

    # Initialize state
    initial_state = {
        "question": question,
        "category": None,
        "agent_output": None,
        "answer": None,
        "tool_calls": None,
        "metadata": {}
    }

    # Execute graph
    print(f"\n{'='*60}")
    print("EXECUTING AGENT GRAPH")
    print(f"{'='*60}")
    print(f"Question: {question}\n")

    final_state = graph.invoke(initial_state)

    print(f"\n{'='*60}")
    print("EXECUTION COMPLETE")
    print(f"{'='*60}")

    return final_state


# ============================================================================
# EXPORT
# ============================================================================

__all__ = [
    'AgentState',
    'create_agent_graph',
    'run_agent',
    'router_node',
    'agent_node',
    'formatter_node',
]
