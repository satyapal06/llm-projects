import os

from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI

load_dotenv()

model_name = os.getenv(
    "GEMINI_MODEL",
    "gemini-3.8-flash"
)

llm = ChatGoogleGenerativeAI(
    model=model_name,
    temperature=0,
)

response = llm.invoke(
    "You are a data engineering expert. "
    "Explain what data quality means in three points."
)

print("\nGemini Response:")
print(response.content)

print("\nModel:", model_name)