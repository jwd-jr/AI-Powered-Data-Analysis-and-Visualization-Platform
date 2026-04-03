"""
Main Streamlit application with authentication
"""
import streamlit as st
import sys
from pathlib import Path

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from config.settings import settings
from config.database import init_db
from src.database.operations import DatabaseOperations
import logging

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler(settings.LOG_FILE),
        logging.StreamHandler()
    ]
)

logger = logging.getLogger(__name__)

# Page config
st.set_page_config(
    page_title=settings.APP_NAME,
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Initialize database
try:
    init_db()
    logger.info("Database initialized successfully")
except Exception as e:
    logger.error(f"Database initialization failed: {e}")
    st.error("Database connection failed! Please check configuration.")

# Session state initialization
if 'authenticated' not in st.session_state:
    st.session_state.authenticated = False
if 'user' not in st.session_state:
    st.session_state.user = None
if 'current_dataset' not in st.session_state:
    st.session_state.current_dataset = None

# Custom CSS
st.markdown("""
    <style>
    .main-header {
        font-size: 3rem;
        font-weight: bold;
        color: #1E88E5;
        text-align: center;
        padding: 20px;
        background: linear-gradient(90deg, #1E88E5 0%, #64B5F6 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
    }
    .metric-card {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 20px;
        border-radius: 10px;
        color: white;
        box-shadow: 0 4px 6px rgba(0,0,0,0.1);
    }
    .success-box {
        background-color: #d4edda;
        border: 1px solid #c3e6cb;
        border-radius: 5px;
        padding: 15px;
        margin: 10px 0;
    }
    .info-box {
        background-color: #d1ecf1;
        border: 1px solid #bee5eb;
        border-radius: 5px;
        padding: 15px;
        margin: 10px 0;
    }
    .stButton>button {
        width: 100%;
        background: linear-gradient(90deg, #1E88E5 0%, #64B5F6 100%);
        color: white;
        border: none;
        padding: 10px 20px;
        border-radius: 5px;
        font-weight: bold;
    }
    .stButton>button:hover {
        background: linear-gradient(90deg, #1565C0 0%, #42A5F5 100%);
    }
    </style>
""", unsafe_allow_html=True)


def login_page():
    """Login/Registration page"""
    st.markdown('<p class="main-header">🧠 Enterprise Data Analyst AI</p>', unsafe_allow_html=True)
    
    st.write("")
    st.write("")
    
    tab1, tab2 = st.tabs(["🔐 Login", "📝 Register"])
    
    # LOGIN TAB
    with tab1:
        st.subheader("Login to your account")
        
        with st.form("login_form"):
            username = st.text_input("Username", placeholder="Enter your username")
            password = st.text_input("Password", type="password", placeholder="Enter your password")
            
            submit = st.form_submit_button("🚀 Login", width="stretch")
            
            if submit:
                if username and password:
                    # Verify credentials
                    if DatabaseOperations.verify_password(username, password):
                        user_dict = DatabaseOperations.get_user_dict(username)
                        st.session_state.authenticated = True
                        st.session_state.user = user_dict
                        st.success("✅ Login successful!")
                        st.rerun()
                    else:
                        st.error("❌ Invalid username or password")
                else:
                    st.warning("⚠️ Please fill all fields")
    
    # REGISTER TAB
    with tab2:
        st.subheader("Create a new account")
        
        with st.form("register_form"):
            new_username = st.text_input("Username", placeholder="Choose a username")
            new_email = st.text_input("Email", placeholder="your.email@example.com")
            new_password = st.text_input("Password", type="password", placeholder="Choose a strong password")
            confirm_password = st.text_input("Confirm Password", type="password", placeholder="Re-enter password")
            
            register = st.form_submit_button("✨ Create Account", width="stretch")
            
            if register:
                if new_username and new_email and new_password and confirm_password:
                    if new_password == confirm_password:
                        try:
                            # Check if user exists
                            existing_user = DatabaseOperations.get_user_by_username(new_username)
                            if existing_user:
                                st.error("❌ Username already exists!")
                            else:
                                # Create user
                                DatabaseOperations.create_user(
                                    username=new_username,
                                    email=new_email,
                                    password=new_password)
                                st.success("✅ Account created! Please login.")
                        except Exception as e:
                            st.error(f"❌ Error creating account: {e}")
                    else:
                        st.error("❌ Passwords don't match!")
                else:
                    st.warning("⚠️ Please fill all fields")
    
    # Demo credentials info
    st.write("")
    st.write("")
    st.info("""
        💡 **Demo Mode**: 
        - Register karo aur login karo to start using the app
        - Ya directly register kar ke test karo
    """)


def main_app():
    """Main application after login"""
    
    # Sidebar
    with st.sidebar:
        st.title(f"👤 {st.session_state.user['username']}")
        st.write(f"📧 {st.session_state.user['email']}")
        
        st.write("---")
        
        # Navigation
        st.subheader("📑 Navigation")
        st.page_link("main.py", label="🏠 Home", icon="🏠")
        st.page_link("pages/_📊_Dashboard.py", label="📊 Dashboard", icon="📊")
        st.page_link("pages/_💬_AI_Chat.py", label="💬 AI Chat", icon="💬")
        st.page_link("pages/_📈_Visualizations.py", label="📈 Visualizations", icon="📈")
        
        if st.session_state.user['is_admin']:
            st.page_link("pages/_👥_Admin.py", label="👥 Admin Panel", icon="👥")
        
        st.write("---")
        
        # Logout button
        if st.button("🚺 Logout", width="stretch"):
            st.session_state.authenticated = False
            st.session_state.user = None
            st.session_state.current_dataset = None
            st.rerun()
        
        # App info
        st.write("---")
        st.caption(f"🤖 {settings.APP_NAME}")
        st.caption(f"v{settings.APP_VERSION}")
    
    # Main content
    st.markdown('<p class="main-header">🏠 Welcome Dashboard</p>', unsafe_allow_html=True)
    
    # Quick stats
    col1, col2, col3, col4 = st.columns(4)
    
    user_datasets = DatabaseOperations.get_user_datasets(st.session_state.user['id'])
    
    with col1:
        st.metric("📁 Total Datasets", len(user_datasets))
    
    with col2:
        ready_datasets = [d for d in user_datasets if d['status'] == 'ready']
        st.metric("✅ Ready Datasets", len(ready_datasets))
    
    with col3:
        processing = [d for d in user_datasets if d['status'] == 'processing']
        st.metric("⏳ Processing", len(processing))
    
    with col4:
        total_queries = sum([len(DatabaseOperations.get_dataset_queries(d['id'])) for d in user_datasets])
        st.metric("💬 Total Queries", total_queries)
    
    st.write("")
    st.write("")
    
    # Recent datasets
    st.subheader("📊 Your Recent Datasets")
    
    if user_datasets:
        for dataset in user_datasets[:5]:  # Show last 5
            with st.expander(f"📄 {dataset['original_filename']} - {dataset['status'].upper()}"):
                col1, col2 = st.columns([2, 1])
                
                with col1:
                    st.write(f"**File Type:** {dataset['file_type']}")
                    st.write(f"**Size:** {dataset['file_size_mb']:.2f} MB")
                    st.write(f"**Uploaded:** {dataset['created_at'].strftime('%Y-%m-%d %H:%M')}")
                    
                    if dataset['total_rows']:
                        st.write(f"**Rows:** {dataset['total_rows']:,} | **Columns:** {dataset['total_columns']}")
                
                with col2:
                    if dataset['status'] == 'ready':
                        if st.button(f"🔍 Analyze", key=f"analyze_{dataset['id']}"):
                            st.session_state.current_dataset = dataset['id']
                            st.switch_page("pages/_💬_AI_Chat.py")
                    elif dataset['status'] == 'processing':
                        st.info("⏳ Processing...")
                    elif dataset['status'] == 'failed':
                        st.error("❌ Failed")
                        if dataset['error_message']:
                            st.caption(dataset['error_message'])
    else:
        st.info("📂 No datasets uploaded yet. Go to Dashboard to upload your first dataset!")
    
    st.write("")
    st.write("")
    
    # Quick actions
    st.subheader("🚀 Quick Actions")
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        if st.button("📤 Upload New Dataset", width="stretch"):
            st.switch_page("pages/_📊_Dashboard.py")
    
    with col2:
        if st.button("💬 Start AI Chat", width="stretch"):
            st.switch_page("pages/_💬_AI_Chat.py")
    
    with col3:
        if st.button("📊 View Analytics", width="stretch"):
            st.switch_page("pages/_📈_Visualizations.py")
    
    # Features overview
    st.write("")
    st.write("")
    st.subheader("✨ Key Features")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("""
        **🤖 AI-Powered Analysis:**
        - Natural language questions
        - Automatic insights generation
        - RAG-based context retrieval
        - Multi-language support (Roman Urdu/English)
        
        **📊 Data Processing:**
        - Automatic data cleaning
        - Multiple file format support (CSV, Excel, PDF)
        - Large dataset handling
        - Memory optimization
        """)
    
    with col2:
        st.markdown("""
        **📈 Visualizations:**
        - Interactive Plotly charts
        - Correlation heatmaps
        - Distribution analysis
        - Custom dashboards
        
        **🔒 Enterprise Features:**
        - Multi-user support
        - Query history
        - Dataset versioning
        - Admin panel
        """)


# Main execution
if __name__ == "__main__":
    if not st.session_state.authenticated:
        login_page()
    else:
        main_app()