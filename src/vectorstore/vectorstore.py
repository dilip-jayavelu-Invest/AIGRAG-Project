#FAISS Vector for embedding and retrieval

from typing import List
from langchain_community.vectorstores import FAISS
from langchain_openai import OpenAIEmbeddings
from langchain.schema import Document

#pyspark
import numpy as np
from pyspark.sql import functions as F, types as T

def _cosine(a, b) -> float:
    a = np.array(a, dtype=float); b = np.array(b, dtype=float)
    denom = (np.linalg.norm(a) * np.linalg.norm(b)) or 1e-12
    return float(np.dot(a, b) / denom)

cosine_udf = F.udf(_cosine, T.FloatType())

# Use VectorStore (FAISS) if Config.USE_SPARK == False
# Use SparkVectorStore if Config.USE_SPARK == True

class SparkVectorStore:
    # source, page, chunk, embedding  
    
    def __init__(self, embeddings_df):
        self.df = embeddings_df.cache()
        _ = self.df.count()   

    def search_by_embedding(self, query_emb, k: int = 5):
        q = F.array(*[F.lit(float(x)) for x in query_emb])
        return (self.df
                .withColumn("score", cosine_udf(F.col("embedding"), q))
                .orderBy(F.col("score").desc())
                .limit(k))
#pyspark


class VectorStore: 
    
    def __init__(self):
        #Initialize with OpenAI embeddings 
        self.embedding = OpenAIEmbeddings()
        self.vectorstore = None
        self.retriever = None
    
    def create_vectorstore(self, documents: List[Document]):
        #embedding documents and creating vector store
        self.vectorstore = FAISS.from_documents(documents, self.embedding)
        self.retriever = self.vectorstore.as_retriever()
    
    def get_retriever(self):
        #Return the retriever
        if self.retriever is None:
            raise ValueError("Vector store not initialized. Call create_vectorstore first.")
        return self.retriever
    
    def retrieve(self, query: str, k: int = 4) -> List[Document]:
        #Retrieve documents based on query
        if self.retriever is None:
            raise ValueError("Vector store not initialized. Call create_vectorstore first.")
        return self.retriever.invoke(query)