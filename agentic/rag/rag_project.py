from dotenv import load_dotenv
import os
from groq import Groq
from create_vectors import embed_text, vector_index

load_dotenv()

groq_client = Groq(api_key=os.getenv("GROQ_API_KEY"))

system_prompt = {
    "role": "system",
    "content": """You are a helpful assistant that answers questions about students based on the documents provided by the student.
    Anything outside the context of the documents should be answered as 'I don't know'
    """
}

user_query = input("YOU: ")

query_vector = embed_text(user_query)

similar_student_docs = vector_index.query(
    vector=query_vector,
    top_k=2,
    include_metadata=True # kasko ho bhanera thaha pauna ko laagi, tyo vector sanga associate bhako data haru as we don't want vector in answer.
)

similar_document_text = ""
for match in similar_student_docs.matches:
    #if score > 0.7, then only add to the similar_document_text
    similar_document_text += match["metadata"]["text"] + "\n"

#? tool calling
#? chunking => overlapping in chunk and how does it help, kasto way ley chunk garna sakinxa, each chunk as a row and nested chunk

#! context engineering
user_prompt = {
    "role": "user",
    "content": f"""User Query: {user_query}
    Relevant Sutdent Documents from where you can answer if the context is related to the user query:
    {similar_document_text}
    """
}

groq_response = groq_client.chat.completions.create(
    model="openai/gpt-oss-20b",
    messages=[system_prompt, user_prompt]
)

result = groq_response.choices[0].message.content
print(f"Agent: {result}")