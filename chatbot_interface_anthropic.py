import streamlit as st
import json
import pandas as pd
from text_to_sql_rag_anthropic import TextToSQLRAG
from vector_store import VectorStore
import os
from dotenv import load_dotenv
import logging
import io
import sys

# Load environment variables
load_dotenv()

# Configure logging to capture console output
class StreamlitHandler(logging.Handler):
    def __init__(self):
        super().__init__()
        self.log_records = []
    
    def emit(self, record):
        self.log_records.append(record)
        # Keep only last 100 records to avoid memory issues
        if len(self.log_records) > 100:
            self.log_records = self.log_records[-100:]

# Page configuration
st.set_page_config(
    page_title="Text-to-SQL RAG Chatbot (Claude)",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for better styling
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 2rem;
    }
    .sub-header {
        font-size: 1.2rem;
        color: #666;
        text-align: center;
        margin-bottom: 2rem;
    }
    .chat-message {
        padding: 1rem;
        border-radius: 0.5rem;
        margin-bottom: 1rem;
        border-left: 4px solid #1f77b4;
    }
    .user-message {
        background-color: #e3f2fd;
        border-left-color: #2196f3;
    }
    .bot-message {
        background-color: #f5f5f5;
        border-left-color: #4caf50;
    }
    .sql-code {
        background-color: #f8f9fa;
        padding: 1rem;
        border-radius: 0.5rem;
        border: 1px solid #dee2e6;
        font-family: 'Courier New', monospace;
        white-space: pre-wrap;
    }
    .results-table {
        margin-top: 1rem;
    }
    .error-message {
        background-color: #ffebee;
        color: #c62828;
        padding: 1rem;
        border-radius: 0.5rem;
        border-left: 4px solid #f44336;
    }
    .log-viewer {
        background-color: #f8f9fa;
        border: 1px solid #dee2e6;
        border-radius: 0.5rem;
        padding: 1rem;
        font-family: 'Courier New', monospace;
        font-size: 0.8rem;
        max-height: 400px;
        overflow-y: auto;
    }
    .step-indicator {
        display: inline-block;
        width: 20px;
        height: 20px;
        border-radius: 50%;
        text-align: center;
        line-height: 20px;
        font-size: 12px;
        margin-right: 8px;
    }
    .step-completed {
        background-color: #4caf50;
        color: white;
    }
    .step-pending {
        background-color: #9e9e9e;
        color: white;
    }
    .step-error {
        background-color: #f44336;
        color: white;
    }
</style>
""", unsafe_allow_html=True)

@st.cache_resource
def initialize_system():
    """Initialize the RAG system with Claude (cached to avoid reloading)"""
    try:
        vector_store = VectorStore()
        # Use a default model that should work
        rag_system = TextToSQLRAG(vector_store, model_name="claude-3-5-sonnet-20241022")
        return rag_system
    except Exception as e:
        st.error(f"Error initializing system: {str(e)}")
        return None

def display_similar_questions(similar_questions_context):
    """Display similar questions in an expandable section"""
    if "No similar questions found" in similar_questions_context:
        return
    
    with st.expander("🔍 Similar Questions Used for Context"):
        st.markdown(similar_questions_context)

def display_schema_context(schema_context):
    """Display schema context in an expandable section"""
    if "Schema information not available" in schema_context:
        return
    
    with st.expander("🗄️ Database Schema"):
        st.markdown(schema_context)

def display_results(results, column_names):
    """Display query results in a nice format"""
    if not results:
        st.info("No results returned from the query.")
        return
    
    # Convert to DataFrame for better display
    df = pd.DataFrame(results)
    
    st.success(f"✅ Query executed successfully! Found {len(results)} rows.")
    
    # Display results
    st.dataframe(df, use_container_width=True)
    
    # Download button
    csv = df.to_csv(index=False)
    st.download_button(
        label="📥 Download Results as CSV",
        data=csv,
        file_name="query_results.csv",
        mime="text/csv"
    )

def display_rag_steps():
    """Display RAG process steps with status indicators"""
    st.subheader("🔄 RAG Process Steps")
    
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.markdown('<div class="step-indicator step-completed">1</div> **Vector Search**', unsafe_allow_html=True)
        st.caption("Find similar questions")
    
    with col2:
        st.markdown('<div class="step-indicator step-completed">2</div> **Schema Retrieval**', unsafe_allow_html=True)
        st.caption("Get database schema")
    
    with col3:
        st.markdown('<div class="step-indicator step-completed">3</div> **SQL Generation**', unsafe_allow_html=True)
        st.caption("Generate SQL with Claude")
    
    with col4:
        st.markdown('<div class="step-indicator step-completed">4</div> **Query Execution**', unsafe_allow_html=True)
        st.caption("Execute on database")

def display_console_logs():
    """Display console logs in an expandable section"""
    with st.expander("📋 Console Logs"):
        # Try to read the log file
        log_content = ""
        try:
            if os.path.exists("rag_system.log"):
                with open("rag_system.log", "r") as f:
                    log_content = f.read()
                # Show last 50 lines
                log_lines = log_content.split('\n')
                recent_logs = log_lines[-50:] if len(log_lines) > 50 else log_lines
                log_content = '\n'.join(recent_logs)
            else:
                log_content = "No log file found. Logs will appear here after processing questions."
        except Exception as e:
            log_content = f"Error reading log file: {str(e)}"
        
        st.markdown(f'<div class="log-viewer">{log_content}</div>', unsafe_allow_html=True)

def main():
    # Header
    st.markdown('<h1 class="main-header">🤖 Text-to-SQL RAG Chatbot (Claude)</h1>', unsafe_allow_html=True)
    st.markdown('<p class="sub-header">Ask questions about your data in natural language and get SQL queries with results using Anthropic\'s Claude!</p>', unsafe_allow_html=True)
    
    # Sidebar
    with st.sidebar:
        st.header("⚙️ Settings")
        
        # Model selection - Updated with current model names
        model_options = [
            "claude-3-5-sonnet-20241022",  # Latest Sonnet
            "claude-3-5-haiku-20241022",   # Latest Haiku
            "claude-3-sonnet-20240229",    # Legacy Sonnet
            "claude-3-haiku-20240307",     # Legacy Haiku
            "claude-3-opus-20240229",      # Legacy Opus
            "claude-3-sonnet",             # Generic names
            "claude-3-haiku",
            "claude-3-opus"
        ]
        selected_model = st.selectbox(
            "Select Claude Model:",
            model_options,
            index=0
        )
        
        # Number of similar questions
        n_similar = st.slider(
            "Number of similar questions to retrieve:",
            min_value=1,
            max_value=10,
            value=3
        )
        
        # Show debug info
        show_debug = st.checkbox("Show debug information", value=True)
        
        # Show console logs
        show_logs = st.checkbox("Show console logs", value=True)
        
        st.markdown("---")
        
        # System info
        st.header("ℹ️ System Info")
        if os.path.exists("training_data.json"):
            with open("training_data.json", "r") as f:
                training_data = json.load(f)
            st.write(f"Training examples: {len(training_data)}")
        
        if os.path.exists("test_data.json"):
            with open("test_data.json", "r") as f:
                test_data = json.load(f)
            st.write(f"Test examples: {len(test_data)}")
        
        # Available databases
        st.header("🗄️ Available Databases")
        db_dirs = []
        if os.path.exists("data_minidev/MINIDEV/dev_databases"):
            db_dirs = [d for d in os.listdir("data_minidev/MINIDEV/dev_databases") 
                      if os.path.isdir(os.path.join("data_minidev/MINIDEV/dev_databases", d))]
        
        for db in sorted(db_dirs):
            st.write(f"• {db}")
    
    # Initialize system
    rag_system = initialize_system()
    
    if rag_system is None:
        st.error("Failed to initialize the RAG system. Please check your setup.")
        return
    
    # Main chat interface
    st.header("💬 Chat Interface")
    
    # Show RAG steps
    display_rag_steps()
    
    # Initialize chat history
    if "messages" not in st.session_state:
        st.session_state.messages = []
    
    # Display chat history
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
    
    # Chat input
    if prompt := st.chat_input("Ask a question about your data..."):
        # Add user message to chat history
        st.session_state.messages.append({"role": "user", "content": prompt})
        
        # Display user message
        with st.chat_message("user"):
            st.markdown(prompt)
        
        # Display assistant response
        with st.chat_message("assistant"):
            with st.spinner(f"🤔 Thinking with {selected_model}..."):
                try:
                    # Reinitialize system with selected model
                    vector_store = VectorStore()
                    rag_system = TextToSQLRAG(vector_store, model_name=selected_model)
                    
                    # Process the question
                    result = rag_system.process_question(prompt)
                    
                except Exception as e:
                    error_msg = f"❌ Error with model {selected_model}: {str(e)}"
                    st.error(error_msg)
                    
                    # Try with a fallback model
                    st.info("🔄 Trying with fallback model...")
                    try:
                        vector_store = VectorStore()
                        rag_system = TextToSQLRAG(vector_store, model_name="claude-3-5-sonnet-20241022")
                        result = rag_system.process_question(prompt)
                        st.success("✅ Successfully used fallback model!")
                    except Exception as fallback_error:
                        st.error(f"❌ Fallback also failed: {str(fallback_error)}")
                        st.session_state.messages.append({"role": "assistant", "content": f"Error: {error_msg}"})
                        return
            
            # Display results
            if result.get('error'):
                st.error(f"❌ Error: {result['error']}")
            else:
                # Show database info
                if result.get('db_id'):
                    st.info(f"🗄️ Database: {result['db_id']}")
                
                # Show generated SQL
                if result.get('sql'):
                    st.subheader("🔧 Generated SQL Query:")
                    st.code(result['sql'], language='sql')
                
                # Show debug information if enabled
                if show_debug:
                    display_similar_questions(result.get('similar_questions_context', ''))
                    display_schema_context(result.get('schema_context', ''))
                
                # Show execution results
                if result.get('results') is not None:
                    st.subheader("📊 Query Results:")
                    display_results(result['results'], result.get('column_names', []))
                elif result.get('row_count', 0) > 0:
                    st.success(f"✅ Query executed successfully! Affected {result['row_count']} rows.")
            
            # Add assistant response to chat history
            response_content = f"Generated SQL for database '{result.get('db_id', 'Unknown')}':\n\n```sql\n{result.get('sql', 'No SQL generated')}\n```"
            if result.get('results'):
                response_content += f"\n\nFound {len(result['results'])} results."
            elif result.get('error'):
                response_content += f"\n\nError: {result['error']}"
            
            st.session_state.messages.append({"role": "assistant", "content": response_content})
    
    # Show console logs if enabled
    if show_logs:
        display_console_logs()
    
    # Clear chat button
    if st.button("🗑️ Clear Chat History"):
        st.session_state.messages = []
        st.rerun()

if __name__ == "__main__":
    main() 