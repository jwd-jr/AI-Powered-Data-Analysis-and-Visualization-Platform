"""
Interactive visualizations dashboard
"""
import streamlit as st
import sys
from pathlib import Path
import pandas as pd

project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root))

from src.visualization.charts import InteractiveCharts
from src.database.operations import DatabaseOperations
import logging

logger = logging.getLogger(__name__)

st.set_page_config(page_title="Visualizations", page_icon="📈", layout="wide")

# Check authentication
if not st.session_state.get('authenticated', False):
    st.error("🔒 Please login first!")
    st.stop()

st.title("📈 Interactive Data Visualizations")

# Initialize charts
charts = InteractiveCharts()

# Dataset selection
datasets = DatabaseOperations.get_user_datasets(st.session_state.user['id'])
ready_datasets = [d for d in datasets if d['status'] == 'ready']

if not ready_datasets:
    st.warning("⚠️ No datasets available!")
    if st.button("📤 Upload Dataset"):
        st.switch_page("_📊_Dashboard.py")
    st.stop()

# Sidebar - Dataset selector
with st.sidebar:
    st.subheader("📊 Dataset Selection")
    
    dataset_names = {d['id']: d['original_filename'] for d in ready_datasets}
    selected_id = st.selectbox(
        "Choose dataset:",
        options=list(dataset_names.keys()),
        format_func=lambda x: dataset_names[x]
    )
    
    current_dataset = DatabaseOperations.get_dataset_by_id(selected_id)
    
    st.info(f"""
    **Dataset Info:**
    - Rows: {current_dataset['total_rows']:,}
    - Columns: {current_dataset['total_columns']}
    """)
    
    st.write("---")
    
    # Chart type selector
    st.subheader("📊 Chart Type")
    chart_type = st.selectbox(
        "Select visualization:",
        [
            "📊 Dashboard Overview",
            "🔵 Scatter Plot",
            "📊 Histogram",
            "🔥 Correlation Heatmap",
            "📦 Box Plot",
            "📉 Multi-Line Chart",
            "📊 Bar Chart"
        ]
    )

# Load data
try:
    df = pd.read_csv(current_dataset['cleaned_file_path'])
    analysis = current_dataset['analysis_results']
except Exception as e:
    st.error(f"❌ Error loading data: {e}")
    st.stop()

# Get column types
numeric_cols = analysis.get('numeric_columns', [])
categorical_cols = analysis.get('categorical_columns', [])

# Main visualization area
if chart_type == "📊 Dashboard Overview":
    st.subheader("📊 Complete Dashboard Overview")
    
    try:
        fig = charts.create_dashboard_summary(df, analysis)
        st.plotly_chart(fig, width="stretch")
    except Exception as e:
        st.error(f"Error creating dashboard: {e}")
    
    # Additional insights
    st.write("---")
    st.subheader("🎯 Key Insights")
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        quality = analysis.get('data_quality', {})
        st.metric(
            "Data Quality Score",
            f"{quality.get('overall_score', 0):.1f}/100",
            delta=quality.get('grade', 'N/A')
        )
    
    with col2:
        missing_pct = analysis.get('missing_values', {}).get('missing_percentage', 0)
        st.metric(
            "Completeness",
            f"{100 - missing_pct:.1f}%"
        )
    
    with col3:
        duplicates = analysis.get('basic_info', {}).get('duplicate_rows', 0)
        st.metric(
            "Duplicate Rows",
            duplicates
        )
    
    # Top correlations table
    st.write("---")
    st.subheader("🔗 Top Correlations")
    
    top_corr = analysis.get('top_correlations', [])[:10]
    if top_corr:
        corr_df = pd.DataFrame(top_corr)
        corr_df = corr_df[['col1', 'col2', 'correlation', 'strength']]
        corr_df.columns = ['Column 1', 'Column 2', 'Correlation', 'Strength']
        st.dataframe(corr_df, width="stretch")
    else:
        st.info("Not enough numeric columns for correlation analysis")

elif chart_type == "🔵 Scatter Plot":
    st.subheader("🔵 Scatter Plot Analysis")
    
    if len(numeric_cols) < 2:
        st.warning("⚠️ At least 2 numeric columns required for scatter plot!")
    else:
        col1, col2, col3 = st.columns(3)
        
        with col1:
            x_col = st.selectbox("X-axis:", numeric_cols, key="scatter_x")
        
        with col2:
            y_col = st.selectbox("Y-axis:", numeric_cols, 
                                index=1 if len(numeric_cols) > 1 else 0,
                                key="scatter_y")
        
        with col3:
            color_col = st.selectbox("Color by (optional):", 
                                    ["None"] + categorical_cols,
                                    key="scatter_color")
        
        # Size option
        size_col = None
        if st.checkbox("Add size dimension"):
            size_col = st.selectbox("Size by:", numeric_cols, key="scatter_size")
        
        try:
            fig = charts.create_scatter(
                df, 
                x_col, 
                y_col,
                color_col=None if color_col == "None" else color_col,
                size_col=size_col
            )
            st.plotly_chart(fig, width="stretch")
            
            # Correlation info
            corr = df[[x_col, y_col]].corr().iloc[0, 1]
            
            st.info(f"""
            **Correlation:** {corr:.3f}
            
            **Interpretation:** 
            - {'Strong' if abs(corr) > 0.7 else 'Moderate' if abs(corr) > 0.4 else 'Weak'} 
            {'positive' if corr > 0 else 'negative'} relationship
            """)
        
        except Exception as e:
            st.error(f"Error creating scatter plot: {e}")

elif chart_type == "📊 Histogram":
    st.subheader("📊 Distribution Analysis")
    
    if not numeric_cols:
        st.warning("⚠️ No numeric columns available!")
    else:
        col1, col2 = st.columns([2, 1])
        
        with col1:
            selected_col = st.selectbox("Select column:", numeric_cols)
        
        with col2:
            bins = st.slider("Number of bins:", 10, 100, 30)
        
        show_normal = st.checkbox("Show normal distribution overlay", value=True)
        
        try:
            fig = charts.create_histogram(
                df,
                selected_col,
                bins=bins,
                show_normal_curve=show_normal
            )
            st.plotly_chart(fig, width="stretch")
            
            # Statistics
            stats = analysis.get('statistics', {}).get(selected_col, {})
            dist_analysis = analysis.get('distribution_analysis', {}).get(selected_col, {})
            
            col1, col2, col3, col4 = st.columns(4)
            
            with col1:
                st.metric("Mean", f"{stats.get('mean', 0):.2f}")
            with col2:
                st.metric("Median", f"{stats.get('median', 0):.2f}")
            with col3:
                st.metric("Std Dev", f"{stats.get('std', 0):.2f}")
            with col4:
                st.metric("Range", f"{stats.get('range', 0):.2f}")
            
            # Distribution info
            if dist_analysis:
                st.info(f"""
                **Distribution Characteristics:**
                - Skewness: {dist_analysis.get('skewness_interpretation', 'N/A')}
                - Kurtosis: {dist_analysis.get('kurtosis_interpretation', 'N/A')}
                - Normal: {'Yes ✅' if dist_analysis.get('is_normal') else 'No ❌'}
                """)
        
        except Exception as e:
            st.error(f"Error creating histogram: {e}")

elif chart_type == "🔥 Correlation Heatmap":
    st.subheader("🔥 Correlation Matrix Heatmap")
    
    if len(numeric_cols) < 2:
        st.warning("⚠️ At least 2 numeric columns required!")
    else:
        try:
            fig = charts.create_correlation_heatmap(df)
            st.plotly_chart(fig, width="stretch")
            
            # Interpretation guide
            st.info("""
            **Correlation Guide:**
            - 🔴 Red (negative): When one variable increases, the other decreases
            - 🔵 Blue (positive): Both variables increase or decrease together
            - ⚪ White (near zero): No clear relationship
            
            **Strength:**
            - |0.7 - 1.0| = Strong
            - |0.4 - 0.7| = Moderate
            - |0.0 - 0.4| = Weak
            """)
        
        except Exception as e:
            st.error(f"Error creating heatmap: {e}")

elif chart_type == "📦 Box Plot":
    st.subheader("📦 Box Plot - Outlier Detection")
    
    if not numeric_cols:
        st.warning("⚠️ No numeric columns available!")
    else:
        col1, col2 = st.columns(2)
        
        with col1:
            selected_col = st.selectbox("Select column:", numeric_cols)
        
        with col2:
            group_by = st.selectbox("Group by (optional):", 
                                   ["None"] + categorical_cols)
        
        try:
            fig = charts.create_boxplot(
                df,
                selected_col,
                group_by=None if group_by == "None" else group_by
            )
            st.plotly_chart(fig, width="stretch")
            
            # Outlier info
            outlier_info = analysis.get('outliers', {}).get(selected_col, {})
            
            if outlier_info:
                col1, col2 = st.columns(2)
                
                with col1:
                    st.metric(
                        "IQR Outliers",
                        outlier_info.get('iqr_outliers', 0),
                        delta=f"{outlier_info.get('iqr_percentage', 0):.1f}%"
                    )
                
                with col2:
                    st.metric(
                        "Z-Score Outliers",
                        outlier_info.get('zscore_outliers', 0),
                        delta=f"{outlier_info.get('zscore_percentage', 0):.1f}%"
                    )
                
                st.info(f"""
                **Valid Range (IQR method):**
                - Lower Bound: {outlier_info.get('lower_bound', 0):.2f}
                - Upper Bound: {outlier_info.get('upper_bound', 0):.2f}
                """)
        
        except Exception as e:
            st.error(f"Error creating box plot: {e}")

elif chart_type == "📉 Multi-Line Chart":
    st.subheader("📉 Multi-Line Comparison")
    
    if len(numeric_cols) < 2:
        st.warning("⚠️ At least 2 numeric columns required!")
    else:
        x_col = st.selectbox("X-axis:", numeric_cols)
        y_cols = st.multiselect("Y-axis (select multiple):", 
                               [col for col in numeric_cols if col != x_col],
                               default=[col for col in numeric_cols if col != x_col][:3])
        
        if y_cols:
            try:
                fig = charts.create_multi_line(df, x_col, y_cols)
                st.plotly_chart(fig, width="stretch")
            except Exception as e:
                st.error(f"Error creating line chart: {e}")
        else:
            st.info("Please select at least one Y-axis column")

elif chart_type == "📊 Bar Chart":
    st.subheader("📊 Bar Chart Analysis")
    
    col1, col2 = st.columns(2)
    
    with col1:
        if categorical_cols:
            x_col = st.selectbox("X-axis (categorical):", categorical_cols)
        else:
            x_col = st.selectbox("X-axis:", df.columns.tolist())
    
    with col2:
        if numeric_cols:
            y_col = st.selectbox("Y-axis (numeric):", numeric_cols)
        else:
            y_col = st.selectbox("Y-axis:", df.columns.tolist())
    
    orientation = st.radio("Orientation:", ["Vertical", "Horizontal"])
    
    try:
        # Aggregate data if needed
        if df[x_col].nunique() > 50:
            st.warning("⚠️ Too many categories! Showing top 20.")
            grouped = df.groupby(x_col)[y_col].mean().sort_values(ascending=False).head(20).reset_index()
        else:
            grouped = df.groupby(x_col)[y_col].mean().reset_index()
        
        fig = charts.create_bar_chart(
            grouped,
            x_col,
            y_col,
            orientation='v' if orientation == "Vertical" else 'h'
        )
        st.plotly_chart(fig, width="stretch")
    
    except Exception as e:
        st.error(f"Error creating bar chart: {e}")

# Download options
st.write("---")
st.subheader("💾 Export Options")

col1, col2 = st.columns(2)

with col1:
    # Download cleaned data
    csv = df.to_csv(index=False).encode('utf-8')
    st.download_button(
        label="📥 Download Cleaned Data (CSV)",
        data=csv,
        file_name=f"cleaned_{current_dataset['original_filename']}",
        mime="text/csv",
        width="stretch"
    )

with col2:
    # Download analysis report
    import json
    analysis_json = json.dumps(analysis, indent=2)
    st.download_button(
        label="📥 Download Analysis Report (JSON)",
        data=analysis_json,
        file_name=f"analysis_{current_dataset['original_filename']}.json",
        mime="application/json",
        width="stretch"
    )