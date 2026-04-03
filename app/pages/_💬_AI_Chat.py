"""
AI Chat interface with RAG
"""
import streamlit as st
import sys
from pathlib import Path
import pandas as pd
import time

project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root))

from src.ai.chat import AIChat
from src.visualization.charts import InteractiveCharts
from src.database.operations import DatabaseOperations
import logging

logger = logging.getLogger(__name__)

st.set_page_config(page_title="AI Chat", page_icon="💬", layout="wide")

# Check authentication
if not st.session_state.get('authenticated', False):
    st.error("🔒 Please login first!")
    st.stop()

st.title("💬 AI Data Analyst Chat")

# Initialize AI Chat
@st.cache_resource
def get_ai_chat():
    return AIChat()

ai_chat = get_ai_chat()
charts = InteractiveCharts()

# Dataset selection
st.sidebar.subheader("📊 Select Dataset")

datasets = DatabaseOperations.get_user_datasets(st.session_state.user['id'])
ready_datasets = [d for d in datasets if d['status'] == 'ready']

if not ready_datasets:
    st.warning("⚠️ No datasets available. Please upload a dataset first!")
    if st.button("📤 Go to Upload"):
        st.switch_page("_📊_Dashboard.py")
    st.stop()

# Dataset selector
dataset_names = {d['id']: d['original_filename'] for d in ready_datasets}
selected_id = st.sidebar.selectbox(
    "Choose dataset:",
    options=list(dataset_names.keys()),
    format_func=lambda x: dataset_names[x],
    index=0 if not st.session_state.current_dataset else 
          list(dataset_names.keys()).index(st.session_state.current_dataset) 
          if st.session_state.current_dataset in dataset_names else 0
)

st.session_state.current_dataset = selected_id

# Get dataset
current_dataset = DatabaseOperations.get_dataset_by_id(selected_id)

if not current_dataset:
    st.error("❌ Dataset not found!")
    st.stop()

# Display dataset info
st.sidebar.info(f"""
**Dataset Info:**
- Rows: {current_dataset['total_rows']:,}
- Columns: {current_dataset['total_columns']}
- Size: {current_dataset['file_size_mb']:.2f} MB
""")

# Load cleaned data
try:
    df = pd.read_csv(current_dataset['cleaned_file_path'])
except Exception as e:
    st.error(f"❌ Error loading dataset: {e}")
    st.stop()

# Chat history initialization
if 'chat_history' not in st.session_state:
    st.session_state.chat_history = []

# Sidebar Quick Stats
with st.sidebar:
    st.divider()
    st.subheader("📊 Quick Stats")
    
    # Data quality score
    quality_score = current_dataset['analysis_results'].get('data_quality', {}).get('overall_score', 0)
    st.metric("Data Quality", f"{quality_score:.1f}/100")
    
    # Top correlations
    st.write("**Top Correlations:**")
    top_corr = current_dataset['analysis_results'].get('top_correlations', [])[:5]
    
    for corr in top_corr:
        st.write(f"• {corr['col1']} ↔ {corr['col2']}: **{corr['correlation']:.3f}**")
    
    st.divider()
    
    # Column info
    st.write("**Columns:**")
    st.write(f"Total: {len(current_dataset['column_names'])}")
    st.write(f"Numeric: {len(current_dataset['analysis_results'].get('numeric_columns', []))}")
    st.write(f"Categorical: {len(current_dataset['analysis_results'].get('categorical_columns', []))}")
    
    # Clear chat button
    st.divider()
    if st.button("🗑️ Clear Chat", width="stretch"):
        st.session_state.chat_history = []
        st.rerun()
    
    # Example questions in sidebar
    with st.expander("💡 Example Questions"):
        st.markdown("""
        **Statistical:**
        - Correlation between columns?
        - Dataset summary?
        - Null values analysis?
        
        **Distribution:**
        - Column distribution?
        - Outlier detection?
        
        **Relationships:**
        - Strong correlations?
        - Variable relationships?
        """)

# Main chat container - full width ChatGPT style
st.divider()

# Display chat history
if not st.session_state.chat_history:
    # Welcome message when chat is empty
    st.markdown("""
    <div style='text-align: center; padding: 60px 20px; color: #888;'>
        <h3>👋 Start a conversation</h3>
        <p>Ask me anything about your data. I can help with statistics, patterns, correlations, and insights.</p>
    </div>
    """, unsafe_allow_html=True)
else:
    for i, message in enumerate(st.session_state.chat_history):
        with st.chat_message(message["role"]):
            st.write(message["content"])
            
            # Show metadata for assistant messages
            if message["role"] == "assistant" and "metadata" in message:
                meta = message["metadata"]
                
                st.caption(f"⏱️ {meta['response_time']:.0f}ms")
                
                # Show visualization if suggested
                if meta.get('viz_suggestion'):
                    viz = meta['viz_suggestion']
                    
                    with st.expander("📊 Recommended Visualization"):
                        try:
                            if viz['type'] == 'scatter' and len(viz['columns']) >= 2:
                                fig = charts.create_scatter(df, viz['columns'][0], viz['columns'][1])
                                st.plotly_chart(fig, width="stretch")
                            
                            elif viz['type'] == 'histogram' and len(viz['columns']) >= 1:
                                fig = charts.create_histogram(df, viz['columns'][0])
                                st.plotly_chart(fig, width="stretch")
                            
                            elif viz['type'] == 'heatmap':
                                fig = charts.create_correlation_heatmap(df)
                                st.plotly_chart(fig, width="stretch")
                            
                            elif viz['type'] == 'boxplot' and len(viz['columns']) >= 1:
                                fig = charts.create_boxplot(df, viz['columns'][0])
                                st.plotly_chart(fig, width="stretch")
                        
                        except Exception as e:
                            st.error(f"Visualization error: {e}")

# Chat input at the bottom
user_question = st.chat_input("Message AI Data Analyst...")

if user_question:
    # Add to history
    st.session_state.chat_history.append({
        "role": "user",
        "content": user_question
    })
    
    # Get AI response
    with st.spinner("🤔 Analyzing your data..."):
        try:
            start_time = time.time()
            
            result = ai_chat.ask_with_rag(
                question=user_question,
                dataset_id=current_dataset['vector_store_id'],
                analysis_results=current_dataset['analysis_results']
            )
            
            response_time = (time.time() - start_time) * 1000
            
            # Add to history
            st.session_state.chat_history.append({
                "role": "assistant",
                "content": result['answer'],
                "metadata": {
                    "response_time": response_time,
                    "columns_mentioned": result.get('columns_mentioned', []),
                    "viz_suggestion": result.get('visualization_suggestion')
                }
            })
            
            # Save to database
            DatabaseOperations.create_query(
                user_id=st.session_state.user['id'],
                dataset_id=current_dataset['id'],
                question=user_question,
                answer=result['answer'],
                context_used=result.get('context_chunks', []),
                response_time_ms=response_time,
                visualization_type=result.get('visualization_suggestion', {}).get('type') if result.get('visualization_suggestion') else None
            )
            
        except Exception as e:
            logger.error(f"Chat error: {e}")
            st.session_state.chat_history.append({
                "role": "assistant",
                "content": f"❌ Error: {str(e)}\n\nPlease try again."
            })
    
    st.rerun()