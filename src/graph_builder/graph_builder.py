#Building the graph for the RAG using LangGraph. Goal is to connect vector db & tools to LLM

from langgraph.graph import StateGraph, END
from src.state.rag_state import RAGState
from src.config.config import Config
from src.nodes.nodes import (
    RAGNodes,
    spark_load_pages_node,
    spark_chunk_node,
    spark_embed_node,
    spark_retrieve_node,
    spark_generate_node
)

def build_graph():
    if Config.USE_SPARK:
        def run(query: str, source_path: str):
            state = RAGState(question=query, spark=Config.get_spark())
            state = spark_load_pages_node(state, source_path)
            state = spark_chunk_node(state, size=1000, overlap=200)
            state = spark_embed_node(state)
            state = spark_retrieve_node(state, k=5)
            state = spark_generate_node(state, llm=Config.get_llm(), instruction="Extract variables from context")
            return state
        return run

class GraphBuilder: 
    
    def __init__(self, retriever, llm):
        #retriever, llm
        self.nodes = RAGNodes(retriever, llm)
        self.graph = None
    
    def build(self):
        
        # Create state graph
        builder = StateGraph(RAGState)
        
        # Add nodes
        builder.add_node("retriever", self.nodes.retrieve_docs)
        builder.add_node("responder", self.nodes.generate_answer)
        
        # Set entry point
        builder.set_entry_point("retriever")
        
        # Add edges
        builder.add_edge("retriever", "responder")
        builder.add_edge("responder", END)
        
        # Compile graph
        self.graph = builder.compile()
        return self.graph
    
    def run(self, question: str) -> dict:
        # Q&A 
        if self.graph is None:
            self.build()
        
        initial_state = RAGState(question=question)
        return self.graph.invoke(initial_state)