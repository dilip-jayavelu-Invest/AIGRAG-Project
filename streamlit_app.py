# Front end for RAG system using Streamlit

from pydoc import doc
import streamlit as st
from pathlib import Path
import sys
import time
from src.graph_builder.graph_builder import build_graph
from src.state.rag_state import RAGState

ROOT = Path(__file__).resolve().parent
SRC = ROOT / "src"
sys.path.append(str(ROOT))
sys.path.append(str(SRC))

# Add src to path
#sys.path.append(str(Path(__file__).parent))


from src.config.config import Config
from src.document_ingestion.document_processor import DocumentProcessor
from src.vectorstore.vectorstore import VectorStore
from src.graph_builder.graph_builder import GraphBuilder 

#PDF_PATH = Path("data/airbnb.pdf")

# Page configuration
st.set_page_config(
    page_title="🤖 RAG Search",
    page_icon="🔍",
    layout="centered"
)

# Simple CSS
st.markdown("""
    <style>
    .stButton > button {
        width: 100%;
        background-color: #4CAF50;
        color: white;
        font-weight: bold;
    }
    </style>
""", unsafe_allow_html=True)

def init_session_state():
    # Initialize variables
    if 'rag_system' not in st.session_state:
        st.session_state.rag_system = None
    if 'initialized' not in st.session_state:
        st.session_state.initialized = False
    if 'history' not in st.session_state:
        st.session_state.history = []

@st.cache_resource
def initialize_rag(): 
    try:
        # Initialize components
        llm = Config.get_llm()
        doc_processor = DocumentProcessor(
            chunk_size=Config.CHUNK_SIZE,
            chunk_overlap=Config.CHUNK_OVERLAP
        )
        vector_store = VectorStore()
        
        # default sources
        #urls = Config.DEFAULT_URLS
        sources = Config.DEFAULT_SOURCES
             
        # Load & Split the documents
        #documents = doc_processor.process_urls(urls)
        documents = doc_processor.load_documents(sources)
        documents = doc_processor.split_documents(documents)

        # Create vector store
        vector_store.create_vectorstore(documents)
        
        # Build graph
        graph_builder = GraphBuilder(
            retriever=vector_store.get_retriever(),
            llm=llm
        )
        graph_builder.build()
        
        return graph_builder, len(documents)
    except Exception as e:
        st.error(f"Failed to initialize: {str(e)}")
        return None, 0

st.sidebar.header("Settings")
#st.sidebar.header("Upload Document")
#uploaded_file = st.sidebar.file_uploader("Upload PDF", type=["pdf"])

# Persist file in session_state
#if uploaded_file is not None:
 #   st.session_state["uploaded_file"] = uploaded_file

#file = st.session_state.get("uploaded_file", None)


use_spark = st.sidebar.toggle("Use PySpark", value=Config.USE_SPARK)
Config.USE_SPARK = use_spark
DEFAULT_PDF_PATH = Path("data/airbnb.pdf")
if not DEFAULT_PDF_PATH.exists():
    st.error(f"Default PDF not found at {DEFAULT_PDF_PATH.resolve()}")
    st.stop()

def main():
    # Main application
    init_session_state()
    
    # Title
    st.title("🔍 RAG Document Search")
    st.markdown("Ask questions about the loaded documents")
    
    # Initialize system
    if not st.session_state.initialized:
        with st.spinner("Loading system..."):
            rag_system, num_chunks = initialize_rag()
            if rag_system:
                st.session_state.rag_system = rag_system
                st.session_state.initialized = True
                st.success(f"✅ System ready! ({num_chunks} document chunks loaded)")
    
    st.markdown("---")
    
    # Search interface
    with st.form("search_form"):
        question = st.text_input(
            "Enter your question:",
            placeholder="What would you like to know?"
        )
        submit = st.form_submit_button("🔍 Search")
    
    # Process search
    # Process search
    if submit and question:
        with st.spinner("Searching..."):
            start_time = time.time()

            if Config.USE_SPARK:
                #uploaded = st.file_uploader("Upload a single SEC filing (PDF)", type=["pdf"])
                #if not uploaded:
                 #   st.warning("Please upload a PDF to use Spark mode.")
                #else:
                 #   pdf_path = f"/tmp/{uploaded.name}"
                  #  with open(pdf_path, "wb") as f:
                   #     f.write(uploaded.read())
                #if file is None:
                 #   st.warning("Please upload a PDF to use Spark mode.")
                #else:
                 #   pdf_path = f"/tmp/{file.name}"
                  #  with open(pdf_path, "wb") as f:
                   #     f.write(file.read())
                    
                    pdf_path = str(DEFAULT_PDF_PATH)

                    run_graph = build_graph()
                    state = run_graph(query=question, source_path=pdf_path)

                    elapsed_time = time.time() - start_time

                # Add to history
                    st.session_state.history.append({
                        'question': question,
                        'answer': state.answer,
                        'time': elapsed_time
                    })

                # Display answer
                    st.markdown("### 💡 Answer")
                    st.success(state.answer)

                    with st.expander("📄 Top Chunks (Spark)"):
                        if state.results_df is not None:
                            st.dataframe(
                                state.results_df.select("page", "chunk", "score").toPandas()
                            )

            else:
            # Python / FAISS path
                if st.session_state.rag_system:
                    result = st.session_state.rag_system.run(question)
                    elapsed_time = time.time() - start_time

                # Add to history
                    st.session_state.history.append({
                        'question': question,
                        'answer': result['answer'],
                        'time': elapsed_time
                    })

                # Display answer
                    st.markdown("### 💡 Answer")
                    st.success(result['answer'])

                    with st.expander("📄 Source Documents"):
                        for i, doc in enumerate(result['retrieved_docs'], 1):
                            page_num = doc.metadata.get("page", None)
                            if page_num is not None:
                                page_num = page_num + 1  # from index 0 to 1
                            else:
                                page_num = "?"
                            st.write(
                            f"📄 **Source:** {doc.metadata.get('source')} (Page {page_num})"
                            )
                            st.text_area(
                                f"Document {i}",
                                doc.page_content[:500] + "...",
                                height=150,
                                disabled=True
                            )

    # Show latest 3 search history
    if st.session_state.history:
        st.markdown("---")
        st.markdown("### 📜 Recent Searches")
        
        for item in reversed(st.session_state.history[-3:]):   
            with st.container():
                st.markdown(f"**Q:** {item['question']}")
                st.markdown(f"**A:** {item['answer'][:200]}...")
                st.caption(f"Time: {item['time']:.2f}s")
                st.markdown("")

if __name__ == "__main__":
    main()