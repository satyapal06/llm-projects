
from agent.graph import agent

result = agent.invoke({
    "messages": [{
        "role": "user",
        "content": """
        Perform a data quality assessment of my customers.csv file.

        Check:
        1. Dataset schema
        2. Missing values
        3. Duplicate customer IDs and duplicate rows
        4. Invalid email addresses
        5. Dataset statistics

        Explain all issues and recommend corrective actions.
        """
    }]
})

print("\n========== DATA QUALITY REPORT ==========\n")
print(result["messages"][-1].content)

print("\n========== EXECUTION TRACE ==========\n")

for message in result["messages"]:
    print(type(message).__name__)

    if getattr(message, "tool_calls", None):
        for tool_call in message.tool_calls:
            print("Tool:", tool_call["name"])