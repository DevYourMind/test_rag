import os
from langchain_ollama import OllamaLLM, OllamaEmbeddings

OLLAMA_BASE_URL = os.getenv('OLLAMA_HOST', 'http://localhost:11434')

def get_llm(model="gpt-oss:20b"):
    return OllamaLLM(model=model, base_url=OLLAMA_BASE_URL,
                     temperature=0)

def get_embeddings():
    return OllamaEmbeddings(model='mxbai-embed-large:latest')