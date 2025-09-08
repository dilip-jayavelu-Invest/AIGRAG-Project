#nodes for rag

#from src.state.rag_state import RAGState
#import re

from src.config.config import Config
from src.state.rag_state import RAGState
from src.vectorstore.vectorstore import VectorStore, SparkVectorStore
from src.document_ingestion.document_processor import (
    load_pdf_pages,
    pages_to_spark,
    chunk_in_spark,
    build_embeddings_df,
    _embed_one_openai
)

def spark_load_pages_node(state: RAGState, source_path: str):
    pages = load_pdf_pages(source_path)
    state.pages_df = pages_to_spark(state.spark, pages, source_path)
    return state

def spark_chunk_node(state: RAGState, size=1000, overlap=200):
    state.chunks_df = chunk_in_spark(state.pages_df, size, overlap)
    return state

def spark_embed_node(state: RAGState):
    state.embeddings_df = build_embeddings_df(state.chunks_df)
    return state

def spark_retrieve_node(state: RAGState, k=5):
    q_emb = _embed_one_openai(state.question)
    vs = SparkVectorStore(state.embeddings_df)
    state.results_df = vs.search_by_embedding(q_emb, k)
    return state

def spark_generate_node(state: RAGState, llm, instruction: str):
    top_chunks = (
        state.results_df
        .select("chunk")
        .limit(3)
        .toPandas()["chunk"]
        .tolist()
    )
    context = "\n\n---\n\n".join(top_chunks)
    prompt = f""" you are a analyst reading 10-k annual filings. 
        Your task is to answer with only the exact values, codes or description from the provided context.
        Do not gues or infer.
    
    Context:{context}

    """
    resp = llm.invoke(prompt)
    state.answer = getattr(resp, "content", str(resp))
    return state

class RAGNodes:

    def __init__(self, retriever, llm):
        #retriever, llm
        self.retriever = retriever
        self.llm = llm

    def retrieve_docs(self, state: RAGState) -> RAGState:
        #rag state
        docs = self.retriever.invoke(state.question)
        return RAGState(
            question=state.question,
            retrieved_docs=docs
        )
    
    def generate_answer(self, state: RAGState) -> RAGState:
        
        # Combine retrieved documents into context
        context = "\n\n".join([doc.page_content for doc in state.retrieved_docs])
        
        # Create prompt
        prompt = f"""you are a analyst reading 10-k annual filings. 
        Your task is to answer with only the exact values, codes or description from the provided context.
        Do not gues or infer. 
        
Context: {context}

Question: {state.question}

"""
        
        # Generate response
        response = self.llm.invoke(prompt)
        #cleaned = self.extract_number(response.content)

        return RAGState(
            question=state.question,
            retrieved_docs=state.retrieved_docs,
            answer=response.content
            #answer=cleaned
        )