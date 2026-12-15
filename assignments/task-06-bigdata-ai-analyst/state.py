"""
Shared LangGraph state for the SQL agent.
"""

from typing import Annotated, TypedDict

from langgraph.graph.message import add_messages


class AnalystState(TypedDict):
    messages: Annotated[list, add_messages]
    question: str        # user's natural-language question
    sql_query: str        # generated SQL
    query_result: str     # tool output (markdown table or error string)
    error_count: int      # retries used so far
    final_answer: str
