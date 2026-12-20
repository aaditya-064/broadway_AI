from dotenv import load_dotenv
import os
from groq import Groq
from create_vectors import embed_text, vector_index
import json

load_dotenv()

groq_client = Groq(api_key=os.getenv("GROQ_API_KEY"))

def search_student_docs(query):
    query_vector = embed_text(query)
    
    similar_docs = vector_index.query(
        vector = query_vector,
        top_k=2,
        include_metadata=True,
    )
    
    similar_document_text = ""
    
    for match in similar_docs.matches:
        similar_document_text += match["metadata"]["text"] + "\n"
    
    return similar_document_text

def get_student_docs_tool_properties():
    text_context_for_llm = {
        "type": "function",
        "function": {
            "name": "search_student_docs",
            "description": """
            Search student documents when the user asks about students or their documents.
            """,
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "The question to search for"
                    }
                },
                "required": ["query"]
            }
        }
    }
    return text_context_for_llm


def run_agent_with_tool(user_query):
    system_prompt = {
        "role": "system",
        "content": """
         You are a helpful assistant that can answer questions based on the student documents.
        If the user asks about the information of a specific student, you should use relevant tools to get the information.
        And, if it asks in general as well, you should be able to answer in a way that the user wants.
        Anything not related to weather information should be answered based on your knowledge.
        """,
    }

    user_prompt = {"role": "user", "content": user_query}

    tools = [get_student_docs_tool_properties()]  # get_kb_knowledge

    function_to_call = {"search_student_docs": search_student_docs}

    messages = [system_prompt, user_prompt]

    llm_response = groq_client.chat.completions.create(
        model="openai/gpt-oss-20b",
        messages=messages, 
        tools=tools, 
        tool_choice="auto"
    )

    llm_answer = llm_response.choices[0].message
    tool_call_decisions = llm_answer.tool_calls
    
    if tool_call_decisions:
        messages.append(llm_answer)
        # call the tool by ourselves based on the agent's tool calling request/decision.
        for tool_call in tool_call_decisions:
            tool_call_id = tool_call.id
            function_name = tool_call.function.name
            function_arguments = json.loads(tool_call.function.arguments)
            print(
                f"Calling function {function_name} with arguments {function_arguments}"
            )

            function_response = function_to_call[function_name](**function_arguments) # --> {"lat": 123, "lng": 456}

            tool_call_response_prompt = {
                "role": "tool",
                "tool_call_id": tool_call_id,
                "name": function_name,
                "content": function_response,
            }

            messages.append(tool_call_response_prompt)
            llm_response = groq_client.chat.completions.create(
                model="openai/gpt-oss-20b", 
                messages=messages,
            )
            
            result = llm_response.choices[0].message.content


    else:
        result = llm_answer.content
        
    return result

user_query = input("YOU: ")
print(f"Agent: {run_agent_with_tool(user_query)}")

