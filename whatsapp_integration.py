import os
import logging
from flask import Flask, request, jsonify
from pipeline.utils.pipeline_initializer import PipelineInitializer
from pipeline.components.config import PipelineConfig
from utils.command_router import try_handle_command
from utils.enums import (
    EmbeddingModelType,
    RerankerModelType,
    LLMModelType,
    VectorStoreType,
    ChunkingStrategyType,
)
from dotenv import load_dotenv

load_dotenv()

app = Flask(__name__)

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)

# Global pipeline instance
rag_pipeline = None

def init_pipeline():
    global rag_pipeline
    resources_dir = "resources"
    if not os.path.exists(resources_dir):
        os.makedirs(resources_dir)
    
    file_paths = []
    if os.path.exists(resources_dir):
        for f in os.listdir(resources_dir):
            full_path = os.path.join(resources_dir, f)
            if os.path.isfile(full_path) and os.path.getsize(full_path) > 0:
                file_paths.append(full_path)
    
    try:
        config = PipelineConfig(
            file_paths=file_paths if file_paths else ["README.MD"], # Fallback to README if resources are empty
            embedding_model_type=EmbeddingModelType.GEMINI,
            vector_store_type=VectorStoreType.FAISS,
            reranker_type=RerankerModelType.NONE,
            llm_type=LLMModelType.GEMINI,
            chunking_strategy_type=ChunkingStrategyType.PARAGRAPH,
            chunk_size=1000,
            chunk_overlap=100,
            top_k=5,
        )
        initializer = PipelineInitializer(config)
        rag_pipeline = initializer.initialize_pipeline()
        logging.info("RAG pipeline initialized for WhatsApp.")
    except Exception as e:
        logging.error(f"Failed to initialize RAG pipeline: {e}")
        rag_pipeline = None

@app.route("/", methods=["GET"])
def hello():
    return "WhatsApp RAG Bot is running!"

@app.route("/webhook", methods=["POST"])
def webhook():
    """
    Webhook endpoint for WhatsApp. 
    This is a simplified version. Actual WhatsApp API (Meta) requires signature verification and more complex JSON.
    """
    data = request.json
    if not data:
        return jsonify({"error": "No data received"}), 400

    user_query = data.get("message", "")
    if not user_query:
        return jsonify({"error": "No message found"}), 400

    logging.info(f"Received query via WhatsApp: {user_query}")

    try:
        if rag_pipeline is None:
            init_pipeline()

        command_response = try_handle_command(user_query, rag_pipeline)
        if command_response is not None:
            return jsonify({
                "status": "success",
                "response": command_response
            })
        
        response_text, contexts, _ = rag_pipeline.run(user_query)
        
        # In a real WhatsApp integration, you would use a library or requests to send a message back
        # to the user via the WhatsApp Business API.
        
        return jsonify({
            "status": "success",
            "response": response_text
        })
    except Exception as e:
        logging.error(f"Error processing WhatsApp message: {e}", exc_info=True)
        return jsonify({"status": "error", "message": str(e)}), 500

if __name__ == "__main__":
    init_pipeline()
    app.run(port=5000)
