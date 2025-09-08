# Load and Split the document  

from csv import reader
from typing import List, Dict, Union
from langchain_community.document_loaders import WebBaseLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain.schema import Document
import pandas as pd
#from typing import List, Union
from pathlib import Path
from langchain_community.document_loaders import (
    WebBaseLoader,
    PyPDFLoader,
    TextLoader,
    PyPDFDirectoryLoader,
    CSVLoader, 
    JSONLoader
)

#from pypdf import PdfReader
from PyPDF2 import PdfReader 
from pyspark.sql import functions as F, types as T #pyspark
from pyspark.sql import SparkSession #pyspark
import numpy as np
from sqlalchemy import text #pyspark 
from src.config.config import Config

def _chunk_text(text: str, chunk_size=1000, chunk_overlap=200) -> List[str]:
    if not text:
        return []
    words = text.split()
    chunks, step, i = [], max(1, chunk_size - chunk_overlap), 0
    while i < len(words):
        chunks.append(" ".join(words[i:i+chunk_size]))
        i += step
    return chunks
    

def _embed_one_openai(text: str) -> List[float]:
    if not text:
        return []
    client = Config.get_openai()
    resp = client.embeddings.create(model=Config.OPENAI_EMBED_MODEL, input=text)
    return resp.data[0].embedding
       
def pages_to_spark(spark, pages: List[Dict], source_path: str):
    # expects [{'page': int, 'text': str}, ...]
    return spark.createDataFrame(pages).withColumn("source", F.lit(source_path))

def make_chunk_udf(chunk_size=1000, chunk_overlap=200):
    def _fn(text: str):
        return _chunk_text(text, chunk_size, chunk_overlap)
    return F.udf(_fn, T.ArrayType(T.StringType()))

def chunk_in_spark(pages_df, chunk_size=1000, chunk_overlap=200):
    chunk_udf = make_chunk_udf(chunk_size, chunk_overlap)
    return (pages_df
        .withColumn("chunk", F.explode(chunk_udf(F.col("text"))))
        .select("source", "page", "chunk"))

def build_embeddings_df(chunks_df):
    embed_udf = F.udf(lambda s: _embed_one_openai(s), T.ArrayType(T.FloatType()))
    return chunks_df.withColumn("embedding", embed_udf(F.col("chunk")))
    
def load_pdf_pages(pdf_path: str):
    from PyPDF2 import PdfReader
    reader = PdfReader(pdf_path)
    return [{"page": i+1, "text": (reader.pages[i].extract_text() or "")}
        for i in range(len(reader.pages))]

class DocumentProcessor:
    
    def __init__(self, chunk_size: int = 800, chunk_overlap: int = 100):
        
        #Split document and define chunk size and overlap
        
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap
        )
    def load_from_url(self, url: str) -> List[Document]:
        #Load from a URL"""
        loader = WebBaseLoader(url)
        return loader.load()

    def load_from_pdf_dir(self, directory: Union[str, Path]) -> List[Document]:
        #Load from all PDFs inside a directory
        loader = PyPDFDirectoryLoader(str(directory))
        return loader.load()

    def load_from_txt(self, file_path: Union[str, Path]) -> List[Document]:
        #Load from a TXT file
        loader = TextLoader(str(file_path), encoding="utf-8")
        return loader.load()

    def load_from_pdf(self, file_path: Union[str, Path]) -> List[Document]:
        #Load from a PDF file
        #loader = PyPDFDirectoryLoader(str("data"))
        loader = PyPDFDirectoryLoader(str(file_path))
        return loader.load()
    
    def load_from_json(self, file_path: Union[str, Path]) -> List[Document]:
    # Load document(s) from a JSON file
        loader = JSONLoader(
        file_path=str(file_path),
        jq_schema='.text',  
        text_content=False  
    )     
        return loader.load()
    
    def load_from_parquet(self, file_path: Union[str, Path]) -> List[Document]:
        #Load from a Parquet file
        df = pd.read_parquet(file_path)

        docs = []
        for idx, row in df.iterrows():
            text = " ".join([f"{col}: {row[col]}" for col in df.columns if pd.notna(row[col])])
            docs.append(
                Document(
                    page_content=text,
                    metadata={"source": str(file_path), "row": idx},
                )
            )
        return docs

    def load_documents(self, sources: List[str]) -> List[Document]:
        #load the files, will take input file in txt, json, csv, pdf, parquet format or a directory of pdfs or a url
        docs: List[Document] = []
        for src in sources:
            if src.startswith("http://") or src.startswith("https://"):
                docs.extend(self.load_from_url(src))
           
            #path = Path("data")
            path = Path(src)
            if path.is_dir():  # PDF directory
                docs.extend(self.load_from_pdf_dir(path))
            elif path.suffix.lower() == ".txt":
                docs.extend(self.load_from_txt(path))
            elif path.suffix.lower() == ".json":
                docs.extend(self.load_from_json(path))
            elif path.suffix.lower() == ".csv":
                loader = CSVLoader(str(path))
                docs.extend(loader.load())
            elif path.suffix.lower() == ".pdf":
                loader = PyPDFLoader(str(path))
                docs.extend(loader.load())
            elif path.suffix.lower() == ".parquet":
                docs.extend(self.load_from_parquet(path))
            else:
                raise ValueError(
                    f"Unsupported source type: {src}. "
                    "Use URL, .txt file, JSON, .csv, .pdf or PDF directory."
                )
        return docs
    
    def split_documents(self, documents: List[Document]) -> List[Document]:
        #split the documents into chunks
        return self.splitter.split_documents(documents)
    
    def process_urls(self, urls: List[str]) -> List[Document]:
        # Load & Split the docs
        docs = self.load_documents(urls)
        return self.split_documents(docs)

    #pyspark    
    
    


