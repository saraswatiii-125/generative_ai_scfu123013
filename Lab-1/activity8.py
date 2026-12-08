import os
from langchain_groq import ChatGroq

api_key = os.getenv("GROQ_API_KEY")
prompt = "Write a poem about a person named pawan."

for temp in [0.1, 0.7, 1.0]:
    llm = ChatGroq(
        api_key=api_key,
        model="openai/gpt-oss-20b",
        temperature=temp,
    )
    print(f"=== Temperature {temp} ===")
    print(llm.invoke([("user", prompt)]).content)
