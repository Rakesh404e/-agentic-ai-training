"""
CLI entry point for the AI Data Analyst agent.

Usage:
    python main.py                # interactive chat loop (SQL agent)
    python main.py --insights     # run the Insight Agent once and print a report
    python main.py "question"     # ask a single question non-interactively
"""

import sys

from dotenv import load_dotenv

load_dotenv()


def chat_loop() -> None:
    from graph import ask

    print("AI Data Analyst -- ask a question about the orders dataset (Ctrl+C or 'exit' to quit).")
    print("Examples:")
    print("  - What was total revenue per category last quarter?")
    print("  - Which city has the highest return rate?")
    print("  - Show the monthly revenue trend for Electronics.")
    print("  - Who are the top 5 customers by lifetime spend?")
    print()

    
    while True:
        try:
            question = input("> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye.")
            break

        if not question:
            continue
        if question.lower() in ("exit", "quit"):
            print("Goodbye.")
            break

        result = ask(question)
        print("\n" + result.get("final_answer", "(no answer produced)") + "\n")


def ask_single(question: str) -> None:
    from graph import ask

    result = ask(question)
    print(result.get("final_answer", "(no answer produced)"))


def run_insights() -> None:
    from analyst.insight_agent import run_insights as _run_insights
    _run_insights()


if __name__ == "__main__":
    if "--insights" in sys.argv:
        run_insights()
    elif len(sys.argv) > 1:
        ask_single(" ".join(a for a in sys.argv[1:] if a != "--insights"))
    else:
        chat_loop()
