from groq import Groq
import os
from dotenv import load_dotenv

load_dotenv()

GROQ_API_KEY = os.getenv("GROQ_API_KEY")
client = Groq(api_key=GROQ_API_KEY)

system_prompt = {
    "role": "system",
    "content": """You are a helpful AI, help users with their questions.
                """
}

K = 3

chat_history = [system_prompt]
while True:
    user_query = input("You: ")
    user_prompt = {
        "role": "user",
        "content": user_query
    }

    chat_history.append(user_prompt)
    
    response = client.chat.completions.create(
        model="openai/gpt-oss-20b",
        messages=chat_history,
        max_tokens=1500,
        temperature=0.7 # randomness introduce garauxa for same input
    )
    result = response.choices[0].message.content

    ai_response_prompt = {
        "role": "assistant",
        "content": result,
    }
    chat_history.append(ai_response_prompt)

    chat_history = [system_prompt] + chat_history[1::-2*K]
    print(result)