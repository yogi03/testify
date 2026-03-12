from langchain_groq import ChatGroq
import os

def get_llm():
    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        raise ValueError("GROQ_API_KEY environment variable not set")
    return ChatGroq(temperature=0.7, model_name="llama-3.3-70b-versatile", groq_api_key=api_key)
