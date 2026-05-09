# mathserver.py
from mcp.server.fastmcp import FastMCP

mcp = FastMCP("Math")

@mcp.tool()
def add(a: int, b: int) -> int:
    """Add two integers. Pass only plain integers, not expressions."""
    return int(a) + int(b)

@mcp.tool()
def multiply(a: int, b: int) -> int:
    """Multiply two integers. Pass only plain integers, not expressions."""
    return int(a) * int(b)

@mcp.tool()
def calculate(expression: str) -> str:
    """
    Safely evaluate a basic math expression like '(3 + 5) * 12'.
    Use this when the user asks a multi-step math question.
    Supports +, -, *, /, parentheses only.
    """
    import re
    # Only allow safe characters
    if not re.match(r'^[\d\s\+\-\*\/\(\)\.]+$', expression):
        return "Error: Invalid expression"
    try:
        result = eval(expression)
        return str(result)
    except Exception as e:
        return f"Error: {e}"

if __name__ == "__main__":
    mcp.run(transport="stdio")