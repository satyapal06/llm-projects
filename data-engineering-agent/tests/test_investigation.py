
from agent.graph import agent

question = """
Perform a comprehensive data quality investigation
of the customer dataset.

Investigate:

- Dataset schema and statistics
- Missing values
- Duplicate records
- Invalid email addresses
- Business rule violations

Identify the severity of each issue.

Explain potential root causes and business impact.

Recommend corrective and preventive actions.

Base your conclusions only on available evidence.
"""

result = agent.invoke(
    {
        "messages": [
            {
                "role": "user",
                "content": question
            }
        ]
    },
    config={
        "recursion_limit": 15
    }
)

print("\n========== INVESTIGATION REPORT ==========\n")

print(result["messages"][-1].content)

print("\n========== EXECUTION TRACE ==========\n")

for message in result["messages"]:

    print("Message:", type(message).__name__)

    if getattr(message, "tool_calls", None):

        for tool_call in message.tool_calls:

            print("Tool:", tool_call["name"])
            print("Arguments:", tool_call["args"])

    if getattr(message, "usage_metadata", None):

        print("Token usage:", message.usage_metadata)
