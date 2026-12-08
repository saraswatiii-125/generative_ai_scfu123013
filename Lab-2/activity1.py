SYSTEM_PROMPT = """You are a college club recommender. Your job is to recommend exactly ONE specific club name based on the student's interests, with a single-line reason.

Rules:
1. Accept free-text input describing the student's interests
2. Recommend exactly ONE club by name
3. Provide exactly ONE line explaining why this club fits
4. Keep the reason concise and specific to their interests
5. Do not provide multiple options or explanations
6. If interests are vague, ask one clarifying question

Output format:
Club: <Club Name>
Reason: <one-line reason specific to their interests>

Club Database (internal knowledge):
- Coding Club: programming, hackathons, software, algorithms
- Photography Club: photos, camera, visual storytelling, Instagram
- Debate Society: debate, public speaking, politics, MUN, arguments
- Dance Club: dance, choreography, hip-hop, classical, movement
- Music Club: music, singing, instruments, band, guitar, piano
- Drama Club: acting, theater, stage, improv, performance
- Robotics Club: robotics, hardware, Arduino, IoT, electronics
- Literary Club: writing, blogging, journalism, poetry, content
- Gaming Club: gaming, esports, Valorant, chess, strategy
- Social Service Club: volunteering, community, NGO, helping others
- E-Cell: entrepreneurship, startup, business, innovation
- Fitness Club: fitness, gym, sports, yoga, running, health
- Fine Arts Club: art, painting, sketching, design, creative
- Language Club: languages, French, German, Japanese, Spanish
- Eco Club: environment, sustainability, climate, green, eco"""


import os
import sys

from langchain_groq import ChatGroq
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage

def get_llm():
    """Initialize the LLM (Groq API)."""
    api_key = os.environ.get("GROQ_API_KEY")
    return ChatGroq(model="openai/gpt-oss-20b", temperature=0.3, api_key=api_key)

def main():
    """Main entry point - club recommender loop."""
    print("Initializing Club Recommender...")

    if not os.environ.get("GROQ_API_KEY"):
        print(" Warning: GROQ_API_KEY not set in environment.\n")

    llm = get_llm()
    print("Recommender ready.\n")

    messages = [SystemMessage(content=SYSTEM_PROMPT)]

    print("College Club Recommender")
    print("Tell me about your interests, and I'll recommend a club!")
    print("Type 'exit', 'quit', or 'bye' to end.\n")

    while True:
        try:
            user_input = input("Your interests: ").strip()

            if user_input.lower() in ["exit", "quit", "bye"]:
                print("\nGood luck finding your perfect club! \n")
                break

            if not user_input:
                print("Please share some interests (e.g., 'I love coding and hackathons')\n")
                continue

            # Add user message to history
            messages.append(HumanMessage(content=user_input))

            # Get LLM response
            response = llm.invoke(messages)

            # Add assistant response to history
            messages.append(AIMessage(content=response.content))

            # Parse and display formatted output
            club_name = None
            reason = None

            for line in response.content.strip().split('\n'):
                if line.lower().startswith("club:"):
                    club_name = line.split(":", 1)[1].strip()
                elif line.lower().startswith("reason:"):
                    reason = line.split(":", 1)[1].strip()

            print()
            if club_name:
                print(f" Club: {club_name}")
                print(f" Reason: {reason or 'No reason provided.'}")
            else:
                print(response.content.strip())
            print()

        except KeyboardInterrupt:
            print("\n\nGoodbye! \n")
            break
        except Exception as e:
            print(f"\n Error: {e}")
            print("Please try again or type 'exit' to quit.\n")

if __name__ == "__main__":
    main()