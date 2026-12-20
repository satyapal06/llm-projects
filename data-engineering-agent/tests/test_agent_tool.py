from agent.graph import agent

result = agent.invoke(
    {
        "messages": [
            {
                "role": "user",
                "content": (
                    "Use the inspect_schema tool "
                    "to inspect my customer CSV. "
                    "Explain the result."
                )
            }
        ]
    }
)

print("\nFINAL RESPONSE:")

print(result["messages"][-1].content)

print("\nEXECUTION TRACE:")

for message in result["messages"]:

    print(
        "Message type:",
        type(message).__name__
    )

    if getattr(message, "tool_calls", None):
        print("Tool calls:", message.tool_calls)

    if getattr(message, "name", None):
        print("Tool name:", message.name)