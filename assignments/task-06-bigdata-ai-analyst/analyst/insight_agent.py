"""
Insight Agent: proactively runs a fixed battery of diagnostic Spark SQL
queries (no user question needed) and asks the LLM to surface the most
significant anomalies/trends in plain English.

Entry point: `python main.py --insights`

Diagnostic queries (5 total), chosen to surface both planted anomalies:
  1. Weekly order COUNT by city              -> should reveal the Bengaluru spike
  2. Return rate by category                  -> should reveal the Furniture spike
  3. Monthly revenue trend (overall)          -> general trend context
  4. Revenue by payment method                -> general mix context
  5. Top 10 customers by lifetime spend       -> general outlier-customer context
"""

import os

from langchain_core.messages import HumanMessage, SystemMessage

from analyst.tools import run_spark_sql

DIAGNOSTIC_QUERIES = {
    "weekly_orders_by_city": """
        SELECT city, date_trunc('week', order_ts) AS week_start, COUNT(*) AS order_count
        FROM orders
        GROUP BY city, date_trunc('week', order_ts)
        ORDER BY order_count DESC
        LIMIT 50
    """,
    "return_rate_by_category": """
        SELECT category,
               COUNT(*) AS total_orders,
               SUM(CASE WHEN status = 'returned' THEN 1 ELSE 0 END) AS returned_orders,
               ROUND(SUM(CASE WHEN status = 'returned' THEN 1 ELSE 0 END) / COUNT(*), 4) AS return_rate
        FROM orders
        GROUP BY category
        ORDER BY return_rate DESC
        LIMIT 50
    """,
    "monthly_revenue_trend": """
        SELECT order_month, ROUND(SUM(revenue), 2) AS total_revenue
        FROM orders
        GROUP BY order_month
        ORDER BY order_month
        LIMIT 50
    """,
    "revenue_by_payment_method": """
        SELECT payment_method, ROUND(SUM(revenue), 2) AS total_revenue, COUNT(*) AS order_count
        FROM orders
        GROUP BY payment_method
        ORDER BY total_revenue DESC
        LIMIT 50
    """,
    "top_customers_by_spend": """
        SELECT customer_id, ROUND(SUM(revenue), 2) AS lifetime_spend
        FROM orders
        WHERE status != 'cancelled'
        GROUP BY customer_id
        ORDER BY lifetime_spend DESC
        LIMIT 10
    """,
}

INSIGHT_SYSTEM_PROMPT = """You are a data analyst. You are given the results
of several diagnostic SQL queries run against an e-commerce orders dataset.
Identify the 3 most significant anomalies or trends in this data and explain
each in 2-3 sentences, citing specific numbers from the results. Focus on
what a business stakeholder would find surprising or actionable -- an
unusual spike, an outlier category, or a notable trend. Do not simply
restate the tables; interpret them."""


def _get_llm():
    from langchain_anthropic import ChatAnthropic
    model_name = os.environ.get("AGENT_MODEL", "claude-sonnet-4-6")
    return ChatAnthropic(model=model_name, temperature=0)


def run_diagnostics() -> dict:
    """Run all diagnostic queries and return {name: markdown_result}."""
    results = {}
    for name, query in DIAGNOSTIC_QUERIES.items():
        results[name] = run_spark_sql.invoke({"query": query.strip()})
    return results


def generate_insight_report(diagnostics: dict) -> str:
    llm = _get_llm()
    context = "\n\n".join(
        f"--- {name} ---\n{result}" for name, result in diagnostics.items()
    )
    messages = [
        SystemMessage(content=INSIGHT_SYSTEM_PROMPT),
        HumanMessage(content=context),
    ]
    response = llm.invoke(messages)
    return response.content if isinstance(response.content, str) else str(response.content)


def run_insights() -> str:
    print("[insight_agent] running diagnostic queries against the orders warehouse...")
    diagnostics = run_diagnostics()
    print("[insight_agent] diagnostics complete. Asking the LLM to identify anomalies...")
    report = generate_insight_report(diagnostics)

    print("\n" + "=" * 60)
    print("INSIGHT REPORT")
    print("=" * 60)
    print(report)
    print("=" * 60)
    return report


if __name__ == "__main__":
    run_insights()
