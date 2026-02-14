import streamlit as st
import logging
import os
from ui.ui_components import display_chat_interface
from utils.file_handling.file_utils import save_uploaded_file
from pipeline.utils.pipeline_initializer import PipelineInitializer
from pipeline.components.config import PipelineConfig
from utils.enums import (
    EmbeddingModelType,
    RerankerModelType,
    LLMModelType,
    VectorStoreType,
    ChunkingStrategyType,
)
from dotenv import load_dotenv

load_dotenv()

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)

def initialize_session_state():
    """Initializes all the session state variables."""
    if 'messages' not in st.session_state:
        st.session_state.messages = []
    if 'pipeline' not in st.session_state:
        st.session_state.pipeline = None
    if 'file_paths' not in st.session_state:
        st.session_state.file_paths = []
    if 'last_uploaded_filenames' not in st.session_state:
        st.session_state.last_uploaded_filenames = []

def initialize_rag_pipeline_from_resources():
    """Initializes the RAG pipeline with files from the resources directory."""
    with st.spinner("Initializing RAG pipeline from resources..."):
        try:
            resources_dir = "resources"
            if not os.path.exists(resources_dir):
                os.makedirs(resources_dir)
            
            file_paths = [os.path.join(resources_dir, f) for f in os.listdir(resources_dir) if os.path.isfile(os.path.join(resources_dir, f))]
            
            if not file_paths:
                st.info("No documents found in the 'resources' directory. Please upload a document to begin.")
                return

            config = PipelineConfig(
                file_paths=file_paths,
                embedding_model_type=EmbeddingModelType.GEMINI,
                vector_store_type=VectorStoreType.FAISS,
                reranker_type=RerankerModelType.NONE,
                llm_type=LLMModelType.GEMINI,
                chunking_strategy_type=ChunkingStrategyType.PARAGRAPH,
                chunk_size=1000,
                chunk_overlap=100,
                top_k=10,
            )
            initializer = PipelineInitializer(config)
            st.session_state.pipeline = initializer.initialize_pipeline()
            st.session_state.file_paths = file_paths
            st.session_state.last_uploaded_filenames = [os.path.basename(p) for p in file_paths]
            st.success("RAG pipeline initialized successfully from resources!")
        except Exception as e:
            st.error(f"Failed to initialize RAG pipeline: {e}")
            logging.error(f"RAG pipeline initialization failed: {e}", exc_info=True)

def add_file_to_pipeline(uploaded_file):
    """Adds a new file to the existing RAG pipeline."""
    with st.spinner(f"Adding '{uploaded_file.name}' to the pipeline..."):
        try:
            file_path = save_uploaded_file(uploaded_file, destination_dir="resources")
            if file_path:
                st.session_state.pipeline.add_document(file_path)
                st.session_state.file_paths.append(file_path)
                st.session_state.last_uploaded_filenames.append(os.path.basename(file_path))
                st.success(f"Successfully added '{os.path.basename(file_path)}' to the pipeline.")
            else:
                st.error("Failed to process uploaded file.")
        except Exception as e:
            st.error(f"Failed to add file to pipeline: {e}")
            logging.error(f"Failed to add file to pipeline: {e}", exc_info=True)

def main():
    st.set_page_config(layout="wide", initial_sidebar_state="collapsed")
    st.title("Social RAG Assistant")
    initialize_session_state()

    if not st.session_state.pipeline:
        initialize_rag_pipeline_from_resources()

    if st.session_state.pipeline:
        display_chat_interface()
        
        uploaded_file = st.file_uploader(
            "Upload another document",
            type=['txt', 'pdf'],
            key="chat_file_uploader",
        )
        if uploaded_file is not None:
            add_file_to_pipeline(uploaded_file)

if __name__ == "__main__":
    main()
