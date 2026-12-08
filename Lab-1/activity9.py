import os
from langchain_groq import ChatGroq

api_key = os.getenv("GROQ_API_KEY")

llm = ChatGroq(
    model="openai/gpt-oss-20b",
    api_key=api_key,
)

# Chat with history
messages = [
    {"role": "system", "content": "You are a helpful assistant."},
]

print("Mini chatbot (type 'exit' to quit):")
while True:
    user_input = input("You: ")
    if user_input.lower() in ["exit", "quit"]:
        break
    
    messages.append({"role": "user", "content": user_input})
    
    response = llm.invoke(messages)
    print(f"Bot: {response.content}")
    
    messages.append({"role": "assistant", "content": response.content})