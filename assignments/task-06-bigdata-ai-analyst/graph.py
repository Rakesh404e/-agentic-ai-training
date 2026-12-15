"""
LangGraph wiring for the SQL agent.

Flow:

    [START] -> planner_node -> sql_generator_node -> executor_node
                                     ^                    |
                                     |  (error &&         | (success)
                                     |   retries < 3)     v
                                     +---- on error   answer_node -> [END]
"""

from langgraph.graph import StateGraph, START, END

from state import AnalystState
from analyst.sql_agent import (
    planner_node,
    sql_generator_node,
    executor_node,
    answer_node,
    route_after_executor,
)


def build_graph():
    graph = StateGraph(AnalystState)

    graph.add_node("planner_node", planner_node)
    graph.add_node("sql_generator_node", sql_generator_node)
    graph.add_node("executor_node", executor_node)
    graph.add_node("answer_node", answer_node)

    graph.add_edge(START, "planner_node")
    graph.add_edge("planner_node", "sql_generator_node")
    graph.add_edge("sql_generator_node", "executor_node")
    graph.add_conditional_edges(
        "executor_node",
        route_after_executor,
        {
            "sql_generator_node": "sql_generator_node",
            "answer_node": "answer_node",
        },
    )
    graph.add_edge("answer_node", END)

    return graph.compile()


def ask(question: str) -> dict:
    """Run the full graph for a single natural-language question."""
    app = build_graph()
    initial_state = {
        "messages": [],
        "question": question,
        "sql_query": "",
        "query_result": "",
        "error_count": 0,
        "final_answer": "",
    }
    result = app.invoke(initial_state)
    return result
