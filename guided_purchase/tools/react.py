"""ReAct action schemas. The model picks one in `think`; graph nodes execute it
(parse_quote_pdf through MCP, ask_employee through a LangGraph interrupt)."""

from __future__ import annotations

from langchain_core.tools import tool


@tool
def parse_quote_pdf(path: str) -> str:
    """Read a supplier quotation PDF the employee attached. Use when an attached file has not been read yet."""
    raise NotImplementedError("executed by the parse_quote node through MCP")


@tool
def ask_employee(question: str) -> str:
    """Ask the employee one short question for the information that is still missing."""
    raise NotImplementedError("executed by the ask_employee node through interrupt()")


REACT_TOOLS = [parse_quote_pdf, ask_employee]
