import streamlit as st
import logging
import time
from prompts import get_provider
from utils.command_router import try_handle_command

class ChatInterface:
    """A class to handle the chat interface for the RAG assistant."""

    STREAMING_CURSOR = "|"

    def __init__(self):
        """Initialize the ChatInterface."""
        ui_provider = get_provider('ui')
        self.welcome_message = ui_provider.get_prompt('welcome')
        self.warning_message = ui_provider.get_prompt('warning')
        self.response_processor = ResponseProcessor()

    def display(self):
        """Display the main chat interface."""
        self._initialize_welcome_message()
        self._display_message_history()
        self._handle_user_input()

    def handle_user_query(self, user_query: str):
        """Handle the user's query and generate a response."""
        logging.info(f"User query received: {user_query}")
        
        self._add_user_message(user_query)
        self._display_user_message(user_query)
        
        if self._is_pipeline_missing():
            self._handle_missing_pipeline()
            return
            
        self._process_user_query(user_query)

    def _initialize_welcome_message(self):
        """Initialize welcome message if no messages exist."""
        if not st.session_state.messages:
            welcome_message = self._create_message(
                role="assistant",
                content=self.welcome_message
            )
            st.session_state.messages.append(welcome_message)

    def _display_message_history(self):
        """Display all messages in the chat history."""
        for message in st.session_state.messages:
            with st.chat_message(message["role"]):
                st.write(message["content"])

    def _handle_user_input(self):
        """Handle user input from chat interface."""
        user_query = st.chat_input("Type your question here...")
        if user_query:
            self.handle_user_query(user_query)

    def _add_user_message(self, user_query: str):
        """Add user message to session state."""
        st.session_state.messages.append({"role": "user", "content": user_query})

    def _display_user_message(self, user_query: str):
        """Display user message in chat."""
        with st.chat_message("user"):
            st.write(user_query)

    def _is_pipeline_missing(self):
        """Check if pipeline is not initialized."""
        return st.session_state.pipeline is None

    def _process_user_query(self, user_query: str):
        """Process user query with initialized pipeline."""
        self._generate_response(user_query)

    def _generate_response(self, user_query: str):
        """Generate and display response for user query."""
        try:
            with st.chat_message("assistant"):
                response_data = self.response_processor.process_query(user_query)
                self._save_assistant_message(response_data)
        except Exception as e:
            self._handle_query_error(e)

    def _handle_missing_pipeline(self):
        """Handle the case when pipeline is not initialized."""
        with st.chat_message("assistant"):
            st.warning(self.warning_message)

        warning_message = self._create_message(
            role="assistant",
            content=self.warning_message
        )
        st.session_state.messages.append(warning_message)
        st.stop()

    def _handle_query_error(self, error: Exception):
        """Handle errors that occur during query processing."""
        logging.error(f"Error processing query: {error}", exc_info=True)
        st.error("Sorry, I encountered an error processing your query. Please try again.")

    def _create_message(self, role: str, content: str, contexts=None, elapsed_time=None):
        """Create a message dictionary with consistent structure."""
        return {
            "role": role,
            "content": content,
            "contexts": contexts or [],
            "elapsed_time": elapsed_time
        }

    def _save_assistant_message(self, response_data: dict):
        """Save assistant message to session state."""
        message = self._create_message(
            role="assistant",
            content=response_data["content"],
            contexts=response_data["contexts"],
            elapsed_time=response_data["elapsed_time"]
        )
        st.session_state.messages.append(message)

        sources = response_data.get("sources") or []
        if sources:
            with st.expander("Sources"):
                for source in sources:
                    st.write(source)

class ResponseProcessor:
    """Handles response generation and processing."""
    
    def process_query(self, user_query: str):
        """Process query and return response data."""
        start_time = time.time()

        command_response = try_handle_command(user_query, st.session_state.pipeline)
        if command_response is not None:
            elapsed_time = time.time() - start_time
            return {
                "content": command_response,
                "contexts": [],
                "elapsed_time": elapsed_time,
                "sources": []
            }

        contexts = self._retrieve_contexts(user_query)
        response_content = self._generate_streaming_response(user_query)
        elapsed_time = time.time() - start_time
        
        return {
            "content": response_content,
            "contexts": contexts,
            "elapsed_time": elapsed_time,
            "sources": st.session_state.pipeline.get_last_sources() if st.session_state.pipeline else []
        }

    def _retrieve_contexts(self, user_query: str):
        """Retrieve contexts from vector store."""
        logging.info("Fetching contexts from vector store...")
        return st.session_state.pipeline.retrieve_context(user_query)

    def _generate_streaming_response(self, user_query: str):
        """Generate streaming response from pipeline."""
        stream_placeholder = st.empty()
            
        logging.info("Starting streaming generation...")
        full_response = ""
        
        for chunk in st.session_state.pipeline.stream_run(user_query):
            if chunk is not None:
                full_response += chunk
                stream_placeholder.markdown(full_response + ChatInterface.STREAMING_CURSOR)
            else:
                logging.warning("Received None chunk from stream_run, skipping")
        
        stream_placeholder.markdown(full_response)
                
        return full_response

def display_chat_interface():
    """Factory function to create and display chat interface."""
    if "messages" not in st.session_state:
        st.session_state.messages = []
    chat_interface = ChatInterface()
    chat_interface.display()

__all__ = ['ChatInterface', 'display_chat_interface']
