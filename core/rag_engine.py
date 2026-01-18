from langchain_community.vectorstores import Chroma
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_classic.chains import RetrievalQA
from .ollama_client import get_llm, get_embeddings

class RAGEngine:
    def __init__(self):
        self.vector_db = None
        self.llm = get_llm()
        self.embeddings = get_embeddings()

    def ingest(self, documents):
        splitter = RecursiveCharacterTextSplitter(chunk_size=800,
                                                  chunk_overlap=100)
        chunks = splitter.split_documents(documents)
        self.vector_db = Chroma.from_documents(
            chunks, self.embeddings, persist_directory="./chroma_db"
        )
    
    def query(self, question):
        if not self.vector_db:
            return {"result": "Сначала загрузите документ.",
                    "source_documents":[]}
        
        retriever = self.vector_db.as_retriever(search_kwargs={
            "k":3})
        qa_chain = RetrievalQA.from_chain_type(
            llm=self.llm, retriever=retriever, return_source_documents=True
        )
        return qa_chain.invoke(question)
    
