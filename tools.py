"""
Tool implementations for the MLflow GenAI POC.

This module defines three simple tools that will be used by the LangChain ReAct agent:
1. weather_tool - Mock weather lookup
2. calculator_tool - Mathematical expression evaluation
3. search_tool - Mock web search

All tools are decorated with @tool for LangChain compatibility and will be
automatically traced by MLflow's autolog functionality.
"""

from langchain_core.tools import tool
import random


@tool
def weather_tool(city: str) -> str:
    """Get the current weather for a given city.

    Args:
        city: The name of the city to get weather for

    Returns:
        A string describing the current weather conditions
    """
    # Mock weather data - in production this would call a real API
    conditions = ["sunny", "cloudy", "rainy", "partly cloudy", "clear"]
    temps = range(50, 85)

    condition = random.choice(conditions)
    temp = random.choice(temps)

    return f"The weather in {city} is currently {condition} with a temperature of {temp}°F."


@tool
def calculator_tool(expression: str) -> str:
    """Evaluate a mathematical expression and return the result.

    Args:
        expression: A mathematical expression as a string (e.g., "15 * 37 + 128")

    Returns:
        The calculated result as a string
    """
    try:
        # Using eval for simplicity - in production use a safer parser like sympy
        # Restrict to basic math operations for safety
        allowed_chars = set("0123456789+-*/() .")
        if not all(c in allowed_chars for c in expression):
            return f"Error: Expression contains invalid characters. Only numbers and +, -, *, /, (, ) are allowed."

        result = eval(expression)
        return f"The result of {expression} is {result}"
    except Exception as e:
        return f"Error calculating expression: {str(e)}"


@tool
def search_tool(query: str) -> str:
    """Search the web for information about a query.

    Args:
        query: The search query string

    Returns:
        Mock search results as a string
    """
    # Mock search results - in production this would call a real search API
    mock_results = {
        "ai": "Recent developments in AI include advances in large language models, "
              "improved multimodal capabilities, and increased focus on AI safety and alignment.",
        "python": "Python is a high-level programming language known for its simplicity and readability. "
                  "The latest version is Python 3.12 with improved performance and new features.",
        "weather": "Weather forecasting uses atmospheric data and computer models to predict future conditions. "
                   "Modern forecasts are highly accurate for 3-5 day predictions.",
        "france": "France is a country in Western Europe known for its culture, cuisine, and history. "
                  "The capital is Paris, and the official language is French.",
    }

    # Find a relevant mock result or return generic
    query_lower = query.lower()
    for key, result in mock_results.items():
        if key in query_lower:
            return f"Search results for '{query}': {result}"

    return f"Search results for '{query}': Found general information about {query}. " \
           f"This is a mock search result for demonstration purposes."


# Export all tools as a list for easy import
ALL_TOOLS = [weather_tool, calculator_tool, search_tool]
