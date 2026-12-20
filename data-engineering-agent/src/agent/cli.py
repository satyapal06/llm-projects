from dotenv import load_dotenv

from agent.graph import build_agent


def main():
    load_dotenv()
    agent = build_agent()

    print("\n===================================")
    print(" DATA ENGINEERING AI AGENT")
    print(" Powered by Gemini + LangGraph")
    print("===================================")

    while True:

        question = input("\nYou: ")

        if question.lower() in ["exit", "quit"]:
            print("Agent stopped.")
            break

        try:

            result = agent.invoke({
                "messages": [
                    {
                        "role": "user",
                        "content": question
                    }
                ]
            })

            final_message = result["messages"][-1]

            print("\n========== AGENT RESPONSE ==========")
            print(final_message.content)

        except Exception as e:

            print("\nAgent error:", str(e))


if __name__ == "__main__":
    main()