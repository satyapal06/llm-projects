import logging

from agent.presentation import render_result
from agent.service import AgentService, SessionLimitReached, save_report

logger = logging.getLogger(__name__)


def main():
    logging.basicConfig(
        level=logging.INFO, format="%(levelname)s %(name)s: %(message)s"
    )
    try:
        service = AgentService(memory=True)
    except (ValueError, OSError, RuntimeError):
        logger.error("Agent configuration failed; verify environment settings")
        return

    print("Data Engineering AI Agent — Gemini + LangGraph")
    print("Commands: /new, exit, quit")
    while True:
        try:
            question = input("\nYou: ").strip()
            if question.lower() in ("exit", "quit"):
                break
            if question == "/new":
                service.new_session()
                print("New conversation started.")
                continue
            if not question:
                continue
            result = service.invoke(question)
            print(render_result(result))
            if result.get("report"):
                print("Report saved:", save_report(result["report"]))
            elif result.get("report_error"):
                print("Report unavailable:", result["report_error"])
        except (KeyboardInterrupt, EOFError):
            break
        except SessionLimitReached as error:
            print(error)
        except Exception as error:  # noqa: BLE001 - CLI boundary
            logger.error(
                "Agent invocation failed (%s); check model access, quota and dataset",
                type(error).__name__,
            )
            # A failed turn can have an incomplete tool-call exchange in its checkpoint.
            service.new_session()
            print("A new conversation will start on the next request.")
    print("Agent stopped.")


if __name__ == "__main__":
    main()
