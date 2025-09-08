#Config file for RAG system

import os
from dotenv import load_dotenv
from langchain.chat_models import init_chat_model

from pathlib import Path

from pyspark.sql import SparkSession #pyspark
from openai import OpenAI #pyspark

# Load environment variables
load_dotenv()

class Config:
    #config setting
    USE_SPARK = True #pyspark
    SPARK_APP_NAME = "SEC-RAG" #pyspark
    SPARK_MASTER = "local[*]"   #pyspark  
    SPARK_SHUFFLE_PARTITIONS  = 8 #pyspark
    SPARK_ENABLE_ARROW = True #pyspark
    OPENAI_EMBED_MODEL = "text-embedding-3-small" #pyspark
    # API Keys
    OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
    
    
    # Model Configuration
    LLM_MODEL = "openai:gpt-4o"
    
    # Document Processing
    CHUNK_SIZE = 1000
    CHUNK_OVERLAP = 200
    
    # Default URLs
    #DEFAULT_URLS = ["https://huggingface.co/datasets/eloukas/edgar-corpus"]
    
    DATA_DIR = Path(__file__).resolve().parent.parent.parent / "data"
    DEFAULT_SOURCES = [str(DATA_DIR / "airbnb.pdf")]

    @classmethod
    def get_llm(cls):
        # LLM model
        os.environ["OPENAI_API_KEY"] = cls.OPENAI_API_KEY
        return init_chat_model(cls.LLM_MODEL)
    
    _openai_client = None #pyspark
    @classmethod
    def get_openai(cls) -> OpenAI:
        if cls._openai_client is None:
            cls._openai_client = OpenAI(api_key=cls.OPENAI_API_KEY)  # uses OPENAI_API_KEY env var
        return cls._openai_client

    #pyspark
    @classmethod
    def get_spark(cls):
        builder = (
            SparkSession.builder
            .appName(cls.SPARK_APP_NAME)
            .master(cls.SPARK_MASTER)
            .config("spark.sql.shuffle.partitions", str(cls.SPARK_SHUFFLE_PARTITIONS))
        )
        if cls.SPARK_ENABLE_ARROW:
            builder = builder.config("spark.sql.execution.arrow.pyspark.enabled", "true")
        return builder.getOrCreate()