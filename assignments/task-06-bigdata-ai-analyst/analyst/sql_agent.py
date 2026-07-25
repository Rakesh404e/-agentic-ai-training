"""
Text-to-SQL agent nodes: planner -> sql_generator -> executor -> answer.

The LLM never sees raw rows from the warehouse -- only:
  - the schema (via get_schema)
  - column stats (via get_column_stats)
  - up to 50 rows of query RESULTS (via run_spark_sql)

This module defines the node functions used by graph.py. Each node takes and
returns a partial AnalystState dict, following the LangGraph convention.
"""

import os
from typing import Optional

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from pydantic import BaseModel, Field

from analyst.tools import get_schema, get_column_stats, run_spark_sql

MAX_RETRIES = 3


def _get_llm():
    """Lazily construct the chat model so importing this module doesn't
    require an API key to be set (useful for tests / guardrail-only usage)."""
    # from langchain_anthropic import ChatAnthropic
    from langchain_openai import ChatOpenAI
    model_name = os.environ.get("AGENT_MODEL", "claude-sonnet-4-6")
    return ChatOpenAI()


class SQLGeneration(BaseModel):
    """Structured output for the SQL-generation step."""
    sql_query: str = Field(description="A single Spark SQL SELECT statement answering the question.")
    reasoning: str = Field(description="One or two sentences on why this query answers the question.")


PLANNER_SYSTEM_PROMPT = """You are the planning step of a data-analyst agent.
You will be given a user's natural-language question about an e-commerce
orders dataset. Decide whether you need to look at the table schema or column
statistics before a SQL query can be written accurately. If you already have
enough general knowledge of a typical orders table (order_id, order_ts,
customer_id, city, category, product_name, quantity, unit_price,
discount_pct, revenue, payment_method, status, order_date, order_month) to
proceed directly to SQL generation, say so plainly. Otherwise, call for
get_schema or get_column_stats. Respond with plain text only -- this step's
output is just planning notes, not SQL."""

SQL_GEN_SYSTEM_PROMPT = """You are a Spark SQL expert. Given a table `orders`
with schema:

  order_id        string
  order_ts        timestamp
  customer_id     string
  city            string
  category        string
  product_name    string
  quantity        int
  unit_price      double
  discount_pct    double
  revenue         double   (already computed as quantity * unit_price * (1 - discount_pct/100))
  payment_method  string
  status          string   (delivered / returned / cancelled)
  order_date      date
  order_month     string   (yyyy-MM, partition column)

Write ONE Spark SQL SELECT statement that answers the user's question.
Rules:
  - SELECT statements only. Never write DDL/DML.
  - Only reference the `orders` table.
  - Prefer aggregations (SUM, COUNT, AVG) over pulling raw rows when the
    question asks for a total, trend, or ranking.
  - Use `status = 'returned'` for return-rate questions
    (return rate = returned orders / total orders for that grouping).
  - "last quarter" / "this month" etc. should be computed relative to the max
    order_date in the table, not the real-world current date, since the
    dataset covers a fixed historical window.
  - Do not include a trailing semicolon.
"""

ANSWER_SYSTEM_PROMPT = """You are a data analyst explaining query results to a
non-technical stakeholder. You will be given the user's original question,
the SQL query that was run, and the resulting data (a markdown table or an
error). Write a clear, plain-English answer with the specific numbers from
the result. Always end your answer with a "SQL used:" section containing the
exact query, in a code block, so the user can verify it themselves. If the
result is an error after all retries were exhausted, say honestly that the
query could not be completed and briefly explain why, without pretending to
have an answer."""


def planner_node(state: dict) -> dict:
    llm = _get_llm()
    question = state["question"]
    messages = [
        SystemMessage(content=PLANNER_SYSTEM_PROMPT),
        HumanMessage(content=f"User question: {question}"),
    ]
    plan = llm.invoke(messages)

    plan_text = plan.content if isinstance(plan.content, str) else str(plan.content)
    needs_schema = any(w in plan_text.lower() for w in ["schema", "column", "stat", "unsure", "need to check"])

    context_notes = [f"Planning notes: {plan_text}"]
    if needs_schema:
        context_notes.append(get_schema.invoke({}))

    return {
        "messages": state.get("messages", []) + [AIMessage(content="\n\n".join(context_notes))],
    }


def sql_generator_node(state: dict) -> dict:
    llm = _get_llm()
    structured_llm = llm.with_structured_output(SQLGeneration)

    question = state["question"]
    prior_error = None
    if state.get("query_result", "").startswith(("QUERY REJECTED", "SPARK ERROR")):
        prior_error = state["query_result"]

    prompt_parts = [f"User question: {question}"]
    # Include planner context notes if present
    for m in state.get("messages", []):
        if isinstance(m, AIMessage):
            prompt_parts.append(f"Context: {m.content}")
    if state.get("sql_query"):
        prompt_parts.append(f"Previous attempt SQL: {state['sql_query']}")
    if prior_error:
        prompt_parts.append(
            f"That previous attempt FAILED with this error:\n{prior_error}\n"
            "Fix the query so it no longer produces this error."
        )

    messages = [
        SystemMessage(content=SQL_GEN_SYSTEM_PROMPT),
        HumanMessage(content="\n\n".join(prompt_parts)),
    ]
    generation: SQLGeneration = structured_llm.invoke(messages)

    return {
        "sql_query": generation.sql_query,
        "messages": state.get("messages", []) + [AIMessage(content=f"Generated SQL: {generation.sql_query}\nReasoning: {generation.reasoning}")],
    }


def executor_node(state: dict) -> dict:
    query = state["sql_query"]
    result = run_spark_sql.invoke({"query": query})

    is_error = result.startswith("QUERY REJECTED") or result.startswith("SPARK ERROR")
    error_count = state.get("error_count", 0) + (1 if is_error else 0)

    return {
        "query_result": result,
        "error_count": error_count,
        "messages": state.get("messages", []) + [AIMessage(content=f"Execution result:\n{result}")],
    }


def route_after_executor(state: dict) -> str:
    """Conditional edge: retry the generator on error (up to MAX_RETRIES),
    otherwise proceed to the answer node."""
    result = state.get("query_result", "")
    is_error = result.startswith("QUERY REJECTED") or result.startswith("SPARK ERROR")
    if is_error and state.get("error_count", 0) < MAX_RETRIES:
        return "sql_generator_node"
    return "answer_node"


def answer_node(state: dict) -> dict:
    llm = _get_llm()
    question = state["question"]
    sql_query = state.get("sql_query", "")
    query_result = state.get("query_result", "")
    error_count = state.get("error_count", 0)

    if query_result.startswith(("QUERY REJECTED", "SPARK ERROR")) and error_count >= MAX_RETRIES:
        final = (
            f"I wasn't able to get a working query after {MAX_RETRIES} attempts. "
            f"The last error was:\n\n{query_result}\n\n"
            f"Last SQL attempted:\n```sql\n{sql_query}\n```"
        )
        return {"final_answer": final, "messages": state.get("messages", []) + [AIMessage(content=final)]}

    messages = [
        SystemMessage(content=ANSWER_SYSTEM_PROMPT),
        HumanMessage(
            content=(
                f"Question: {question}\n\n"
                f"SQL run:\n{sql_query}\n\n"
                f"Result:\n{query_result}"
            )
        ),
    ]
    response = llm.invoke(messages)
    final = response.content if isinstance(response.content, str) else str(response.content)
    return {"final_answer": final, "messages": state.get("messages", []) + [AIMessage(content=final)]}
