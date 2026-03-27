import os
from openai import OpenAI
from src.rag.pipeline import CodeRAGPipeline

def generate_code_node(state):
    query = state["input"]
    gemini_client = OpenAI(api_key=os.getenv("GEMINI_API_KEY"), base_url="https://generativelanguage.googleapis.com/v1beta")
    rag_pipeline = CodeRAGPipeline(state["embeddings"], state["vectorstore"])
    similar_docs = rag_pipeline.retrieve_similar_tasks(query)
    formatted_prompt = rag_pipeline.format_prompt(query, similar_docs)

    response = gemini_client.chat.completions.create(
        model="models/gemini-1.5-flash",
        messages=[
            {"role": "system", "content": "You are a helpful Python code generator, returning only the code."},
            {"role": "user", "content": formatted_prompt}
        ],
        temperature=0.4,
        max_tokens=500
    )
    return {
        "messages": [{"role": "assistant", "content": response.choices[0].message.content}]
    }