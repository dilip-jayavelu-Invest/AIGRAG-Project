# RAG state  

#rom typing import List
from pydantic import BaseModel
from langchain.schema import Document

#pyspark
from dataclasses import dataclass
from typing import List, Optional, Any
    
class RAGState(BaseModel):
    
    question: str
    retrieved_docs: List[Document] = []
    answer: str = ""

    #spark
    spark: Optional[Any] = None
    pages_df: Optional[Any] = None
    chunks_df: Optional[Any] = None
    embeddings_df: Optional[Any] = None
    results_df: Optional[Any] = None