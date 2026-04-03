"""
Admin panel for system monitoring
"""
import streamlit as st
import sys
from pathlib import Path
import pandas as pd
from datetime import datetime, timedelta

project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root))

from src.database.operations import DatabaseOperations
from config.database import get_db
from src.database.models import User, Dataset, Query, SystemMetrics

st.set_page_config(page_title="Admin Panel", page_icon="👥", layout="wide")

# Check authentication and admin status
if not st.session_state.get('authenticated', False):
    st.error("🔒 Please login first!")
    st.stop()

if not st.session_state.user['is_admin']:
    st.error("⛔ Admin access required!")
    st.stop()

st.title("👥 Admin Panel")

# Tabs
tab1, tab2, tab3, tab4 = st.tabs([
    "📊 System Overview",
    "👤 User Management",
    "📁 Dataset Management",
    "📈 Analytics"
])

# TAB 1: SYSTEM OVERVIEW
with tab1:
    st.subheader("📊 System Overview")
    
    try:
        with get_db() as db:
            # Get counts
            total_users = db.query(User).count()
            total_datasets = db.query(Dataset).count()
            total_queries = db.query(Query).count()
            
            # Active users (logged in last 7 days)
            week_ago = datetime.utcnow() - timedelta(days=7)
            active_users = db.query(User).filter(User.updated_at >= week_ago).count()
            
            # Recent datasets
            recent_datasets = db.query(Dataset).filter(
                Dataset.created_at >= week_ago
            ).count()
    
    except Exception as e:
        st.error(f"Error fetching stats: {e}")
        st.stop()
    
    # Metrics
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric("👥 Total Users", total_users)
    
    with col2:
        st.metric("📁 Total Datasets", total_datasets)
    
    with col3:
        st.metric("💬 Total Queries", total_queries)
    
    with col4:
        st.metric("🔥 Active Users (7d)", active_users)
    
    st.write("---")
    
    # Recent activity
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("📤 Recent Uploads")
        
        try:
            with get_db() as db:
                recent = db.query(Dataset).order_by(
                    Dataset.created_at.desc()
                ).limit(10).all()
                
                for dataset in recent:
                    user = db.query(User).filter(User.id == dataset.user_id).first()
                    st.write(f"**{dataset.original_filename}**")
                    st.caption(f"User: {user.username} | {dataset.created_at.strftime('%Y-%m-%d %H:%M')}")
                    st.divider()
        
        except Exception as e:
            st.error(f"Error: {e}")
    
    with col2:
        st.subheader("💬 Recent Queries")
        
        try:
            with get_db() as db:
                recent_q = db.query(Query).order_by(
                    Query.created_at.desc()
                ).limit(10).all()
                
                for query in recent_q:
                    user = db.query(User).filter(User.id == query.user_id).first()
                    st.write(f"**Q:** {query.question[:50]}...")
                    st.caption(f"User: {user.username} | {query.created_at.strftime('%Y-%m-%d %H:%M')}")
                    st.divider()
        
        except Exception as e:
            st.error(f"Error: {e}")

# TAB 2: USER MANAGEMENT
with tab2:
    st.subheader("👤 User Management")
    
    try:
        with get_db() as db:
            users = db.query(User).all()
            
            # User table
            user_data = []
            for user in users:
                user_datasets = db.query(Dataset).filter(Dataset.user_id == user.id).count()
                user_queries = db.query(Query).filter(Query.user_id == user.id).count()
                
                user_data.append({
                    'Username': user.username,
                    'Email': user.email,
                    'Admin': '✅' if user.is_admin else '❌',
                    'Active': '✅' if user.is_active else '❌',
                    'Datasets': user_datasets,
                    'Queries': user_queries,
                    'Created': user.created_at.strftime('%Y-%m-%d')
                })
            
            df_users = pd.DataFrame(user_data)
            st.dataframe(df_users, width="stretch")
    
    except Exception as e:
        st.error(f"Error: {e}")
    
    st.write("---")
    
    # Create new admin user
    st.subheader("➕ Create Admin User")
    
    with st.form("create_admin"):
        admin_username = st.text_input("Username")
        admin_email = st.text_input("Email")
        admin_password = st.text_input("Password", type="password")
        
        if st.form_submit_button("Create Admin"):
            try:
                DatabaseOperations.create_user(
                    username=admin_username,
                    email=admin_email,
                    password=admin_password,
                    is_admin=True
                )
                st.success("✅ Admin user created!")
                st.rerun()
            except Exception as e:
                st.error(f"Error: {e}")

# TAB 3: DATASET MANAGEMENT
with tab3:
    st.subheader("📁 All Datasets")
    
    try:
        with get_db() as db:
            all_datasets = db.query(Dataset).order_by(
                Dataset.created_at.desc()
            ).all()
            
            dataset_data = []
            for ds in all_datasets:
                user = db.query(User).filter(User.id == ds.user_id).first()
                
                dataset_data.append({
                    'ID': ds.id[:8],
                    'Filename': ds.original_filename,
                    'User': user.username,
                    'Size (MB)': f"{ds.file_size_mb:.2f}",
                    'Rows': ds.total_rows if ds.total_rows else 'N/A',
                    'Columns': ds.total_columns if ds.total_columns else 'N/A',
                    'Status': ds.status,
                    'Created': ds.created_at.strftime('%Y-%m-%d')
                })
            
            df_datasets = pd.DataFrame(dataset_data)
            st.dataframe(df_datasets, width="stretch")
            
            # Summary stats
            st.write("---")
            col1, col2, col3 = st.columns(3)
            
            with col1:
                total_size = sum([ds.file_size_mb for ds in all_datasets])
                st.metric("💾 Total Storage", f"{total_size:.2f} MB")
            
            with col2:
                ready = len([ds for ds in all_datasets if ds.status == 'ready'])
                st.metric("✅ Ready", ready)
            
            with col3:
                processing = len([ds for ds in all_datasets if ds.status == 'processing'])
                st.metric("⏳ Processing", processing)
    
    except Exception as e:
        st.error(f"Error: {e}")

# TAB 4: ANALYTICS
with tab4:
    st.subheader("📈 System Analytics")
    
    # Usage over time
    st.write("**Dataset Uploads Over Time**")
    
    try:
        with get_db() as db:
            datasets = db.query(Dataset).all()
            
            # Group by date
            upload_dates = [ds.created_at.date() for ds in datasets]
            df_uploads = pd.DataFrame({'date': upload_dates})
            df_uploads['count'] = 1
            df_grouped = df_uploads.groupby('date').count().reset_index()
            
            st.line_chart(df_grouped.set_index('date'))
    
    except Exception as e:
        st.error(f"Error: {e}")
    
    st.write("---")
    
    # File type distribution
    st.write("**File Type Distribution**")
    
    try:
        with get_db() as db:
            datasets = db.query(Dataset).all()
            file_types = [ds.file_type for ds in datasets]
            
            df_types = pd.DataFrame({'type': file_types})
            type_counts = df_types['type'].value_counts()
            
            st.bar_chart(type_counts)
    
    except Exception as e:
        st.error(f"Error: {e}")