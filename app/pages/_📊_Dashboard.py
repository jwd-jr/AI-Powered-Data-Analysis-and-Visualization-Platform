"""
Data upload and management dashboard
"""
import streamlit as st
import sys
from pathlib import Path
import pandas as pd
import uuid

project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root))

from config.settings import settings
from src.data_processing.loader import FileLoader
from src.data_processing.cleaner import DataCleaner
from src.data_processing.analyzer import DataAnalyzer
from src.ai.vector_store import VectorStore
from src.database.operations import DatabaseOperations
import logging

logger = logging.getLogger(__name__)

st.set_page_config(page_title="Dashboard", page_icon="📊", layout="wide")

# Check authentication
if not st.session_state.get('authenticated', False):
    st.error("🔒 Please login first!")
    st.stop()

st.title("📊 Data Upload & Management Dashboard")

# Tab layout
tab1, tab2, tab3 = st.tabs(["📤 Upload New Dataset", "📁 My Datasets", "🧹 Data Cleaning"])

# TAB 1: UPLOAD
with tab1:
    st.subheader("📤 Upload Your Dataset")
    
    st.info(f"""
    **Supported Formats:** {', '.join(settings.ALLOWED_EXTENSIONS)}
    
    **Max File Size:** {settings.MAX_FILE_SIZE_MB} MB
    """)
    
    uploaded_file = st.file_uploader(
        "Choose a file",
        type=settings.ALLOWED_EXTENSIONS,
        help="Upload CSV, Excel, PDF, or text files"
    )
    
    if uploaded_file is not None:
        # File info
        file_size_mb = uploaded_file.size / (1024 * 1024)
        
        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric("📄 Filename", uploaded_file.name)
        with col2:
            st.metric("📦 Size", f"{file_size_mb:.2f} MB")
        with col3:
            file_ext = uploaded_file.name.split('.')[-1]
            st.metric("📋 Type", file_ext.upper())
        
        # Check file size
        if file_size_mb > settings.MAX_FILE_SIZE_MB:
            st.error(f"❌ File too large! Max size: {settings.MAX_FILE_SIZE_MB} MB")
            st.stop()
        
        # Process button
        if st.button("🚀 Process Dataset", type="primary", width="stretch"):
            
            with st.spinner("🔄 Processing your dataset..."):
                try:
                    # Save uploaded file
                    filename = f"{uuid.uuid4()}_{uploaded_file.name}"
                    file_path = Path(settings.UPLOAD_DIR) / filename
                    
                    with open(file_path, 'wb') as f:
                        f.write(uploaded_file.getbuffer())
                    
                    st.success("✅ File uploaded successfully!")
                    
                    # Load data
                    st.info("📖 Loading data...")
                    loader = FileLoader()
                    df = loader.load(file_path)
                    
                    if df is None:
                        st.error("❌ Failed to load file!")
                        st.stop()
                    
                    st.success(f"✅ Loaded {len(df)} rows, {len(df.columns)} columns")
                    
                    # Preview
                    st.write("**Data Preview:**")
                    st.dataframe(df.head(10), width="stretch")
                    
                    # Clean data
                    st.info("🧹 Cleaning data...")
                    cleaner = DataCleaner()
                    df_clean, cleaning_report = cleaner.clean(df)
                    
                    # Save cleaned data
                    cleaned_filename = f"cleaned_{filename}"
                    cleaned_path = Path(settings.PROCESSED_DIR) / cleaned_filename
                    df_clean.to_csv(cleaned_path, index=False)
                    
                    st.success("✅ Data cleaned!")
                    
                    with st.expander("📋 Cleaning Report"):
                        for line in cleaning_report:
                            st.text(line)
                    
                    # Analyze data
                    st.info("📊 Analyzing data...")
                    analyzer = DataAnalyzer()
                    analysis_results = analyzer.analyze_complete(df_clean)
                    
                    st.success("✅ Analysis complete!")
                    
                    # Create vector embeddings
                    st.info("🔮 Creating embeddings for AI chat...")
                    vector_store = VectorStore()
                    dataset_id = str(uuid.uuid4())
                    
                    # Add data to vector store
                    vector_store.add_dataframe(df_clean, dataset_id)
                    vector_store.add_analysis_results(analysis_results, dataset_id)
                    
                    st.success("✅ Embeddings created!")
                    
                    # Save to database
                    st.info("💾 Saving to database...")
                    dataset = DatabaseOperations.create_dataset(
                        user_id=st.session_state.user['id'],
                        filename=filename,
                        original_filename=uploaded_file.name,
                        file_type=file_ext,
                        file_size_mb=file_size_mb,
                        file_path=str(file_path),
                        cleaned_file_path=str(cleaned_path),
                        total_rows=len(df_clean),
                        total_columns=len(df_clean.columns),
                        column_names=df_clean.columns.tolist(),
                        data_types={col: str(dtype) for col, dtype in df_clean.dtypes.items()},
                        analysis_results=analysis_results,
                        cleaning_report=cleaning_report,
                        vector_store_id=dataset_id,
                        is_vectorized=True,
                        status='ready'
                    )
                    
                    st.success("✅ Dataset saved to database!")
                    
                    # Store in session
                    st.session_state.current_dataset = dataset['id']
                    
                    st.balloons()
                    
                    st.success("""
                    🎉 **Dataset processing complete!**
                    
                    You can now go to the AI Chat tab to ask questions!
                    """)
                    
                    if st.button("💬 Go to AI Chat", type="primary"):
                        st.switch_page("_💬_AI_Chat.py")
                
                except Exception as e:
                    logger.error(f"Error processing dataset: {e}")
                    st.error(f"❌ Error: {e}")

# TAB 2: MY DATASETS
with tab2:
    st.subheader("📁 Your Datasets")
    
    datasets = DatabaseOperations.get_user_datasets(st.session_state.user['id'])
    
    if datasets:
        # Filter options
        col1, col2, col3 = st.columns(3)
        
        with col1:
            status_filter = st.selectbox(
                "Status Filter",
                ["All", "ready", "processing", "failed"]
            )
        
        with col2:
            sort_by = st.selectbox(
                "Sort By",
                ["Newest First", "Oldest First", "Largest First", "Smallest First"]
            )
        
        # Apply filters
        filtered_datasets = datasets
        
        if status_filter != "All":
            filtered_datasets = [d for d in datasets if d['status'] == status_filter]
        
        # Sort
        if sort_by == "Newest First":
            filtered_datasets.sort(key=lambda x: x['created_at'], reverse=True)
        elif sort_by == "Oldest First":
            filtered_datasets.sort(key=lambda x: x['created_at'])
        elif sort_by == "Largest First":
            filtered_datasets.sort(key=lambda x: x['file_size_mb'], reverse=True)
        else:
            filtered_datasets.sort(key=lambda x: x['file_size_mb'])
        
        st.write(f"**Showing {len(filtered_datasets)} dataset(s)**")
        
        # Display datasets
        for dataset in filtered_datasets:
            with st.container():
                col1, col2, col3 = st.columns([3, 2, 1])
                
                with col1:
                    status_icon = {
                        'ready': '✅',
                        'processing': '⏳',
                        'failed': '❌',
                        'uploaded': '📤'
                    }.get(dataset['status'], '❓')
                    
                    st.write(f"### {status_icon} {dataset['original_filename']}")
                    st.caption(f"Uploaded: {dataset['created_at'].strftime('%Y-%m-%d %H:%M')}")
                
                with col2:
                    if dataset['total_rows']:
                        st.metric("Rows", f"{dataset['total_rows']:,}")
                        st.metric("Columns", dataset['total_columns'])
                    st.metric("Size", f"{dataset['file_size_mb']:.2f} MB")
                
                with col3:
                    if dataset['status'] == 'ready':
                        if st.button("💬 Chat", key=f"chat_{dataset['id']}"):
                            st.session_state.current_dataset = dataset['id']
                            st.switch_page("_💬_AI_Chat.py")
                        
                        if st.button("📊 Analyze", key=f"analyze_{dataset['id']}"):
                            st.session_state.current_dataset = dataset['id']
                            st.switch_page("_📈_Visualizations.py")
                    
                    if st.button("🗑️ Delete", key=f"delete_{dataset['id']}", type="secondary"):
                        if DatabaseOperations.delete_dataset(dataset['id']):
                            # Also delete from vector store
                            if dataset['vector_store_id']:
                                vector_store = VectorStore()
                                vector_store.delete_dataset(dataset['vector_store_id'])
                            st.success("✅ Dataset deleted!")
                            st.rerun()
                
                st.divider()
    else:
        st.info("📂 No datasets uploaded yet. Upload your first dataset in the 'Upload New Dataset' tab!")

# TAB 3: DATA CLEANING
with tab3:
    st.subheader("🧹 Data Cleaning Options")
    
    st.info("""
    **Automatic Cleaning Features:**
    
    ✅ **Duplicate Removal** - Remove exact duplicate rows
    
    ✅ **Missing Value Handling** - Fill nulls intelligently:
    - Numeric columns → Median
    - Categorical columns → Mode
    
    ✅ **Outlier Treatment** - Cap outliers using IQR method
    
    ✅ **Column Name Cleaning** - Standardize names
    
    ✅ **Data Type Optimization** - Reduce memory usage
    
    ✅ **Constant Column Removal** - Remove columns with single value
    """)
    
    st.write("**Cleaning Strategy:**")
    
    strategy = st.radio(
        "Choose cleaning approach:",
        ["Auto (Recommended)", "Conservative", "Aggressive"],
        help="Auto: Balanced cleaning | Conservative: Minimal changes | Aggressive: Maximum cleaning"
    )
    
    st.success("""
    💡 **Tip:** All datasets are automatically cleaned during upload using the 'Auto' strategy.
    You can re-process any dataset with a different strategy if needed.
    """)