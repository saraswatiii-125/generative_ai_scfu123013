import os
from langchain_groq import ChatGroq

api_key = os.getenv("GROQ_API_KEY")

llm = ChatGroq(
    model="openai/gpt-oss-20b",
    temperature=0.7,
    api_key=api_key,
)

# Set the role via system message
messages = [
    {"role": "system", "content": "You are an AI/ML tutor. Help students understand machine learning concepts."},
]

print("AI/ML Tutor Chatbot (type 'exit' to quit):")
while True:
    user_input = input("You: ")
    if user_input.lower() in ["exit", "quit"]:
        break
    
    messages.append({"role": "user", "content": user_input})
    response = llm.invoke(messages)
    print(f"Tutor: {response.content}")
    messages.append({"role": "assistant", "content": response.content})