"""
Interactive Plotly visualizations
"""
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import pandas as pd
import numpy as np
from typing import Optional, List, Dict
import logging

logger = logging.getLogger(__name__)


class InteractiveCharts:
    """Interactive chart generator using Plotly"""
    
    def __init__(self, theme: str = "plotly"):
        """
        Args:
            theme: Plotly theme (plotly, plotly_white, plotly_dark, ggplot2, seaborn, simple_white)
        """
        self.theme = theme
    
    def create_scatter(
        self, 
        df: pd.DataFrame, 
        x_col: str, 
        y_col: str,
        color_col: Optional[str] = None,
        size_col: Optional[str] = None,
        title: Optional[str] = None
    ) -> go.Figure:
        """
        Interactive scatter plot with trendline
        
        Args:
            df: DataFrame
            x_col: X-axis column
            y_col: Y-axis column
            color_col: Optional color grouping column
            size_col: Optional size column
            title: Plot title
        
        Returns:
            Plotly Figure
        """
        try:
            if title is None:
                title = f"{x_col} vs {y_col}"
            
            fig = px.scatter(
                df,
                x=x_col,
                y=y_col,
                color=color_col,
                size=size_col,
                trendline="ols",
                template=self.theme,
                title=title,
                labels={x_col: x_col, y_col: y_col}
            )
            
            # Calculate and display correlation
            corr = df[[x_col, y_col]].corr().iloc[0, 1]
            
            fig.add_annotation(
                text=f"Correlation: {corr:.3f}",
                xref="paper", yref="paper",
                x=0.02, y=0.98,
                showarrow=False,
                bgcolor="white",
                bordercolor="black",
                borderwidth=1
            )
            
            fig.update_layout(
                hovermode='closest',
                height=600
            )
            
            logger.info(f"Created scatter plot: {x_col} vs {y_col}")
            return fig
            
        except Exception as e:
            logger.error(f"Error creating scatter plot: {e}")
            raise
    
    def create_histogram(
        self,
        df: pd.DataFrame,
        column: str,
        bins: int = 30,
        show_normal_curve: bool = True,
        title: Optional[str] = None
    ) -> go.Figure:
        """
        Interactive histogram with distribution curve
        
        Args:
            df: DataFrame
            column: Column name
            bins: Number of bins
            show_normal_curve: Show normal distribution overlay
            title: Plot title
        
        Returns:
            Plotly Figure
        """
        try:
            if title is None:
                title = f"Distribution of {column}"
            
            data = df[column].dropna()
            
            fig = go.Figure()
            
            # Histogram
            fig.add_trace(go.Histogram(
                x=data,
                nbinsx=bins,
                name='Frequency',
                marker_color='skyblue',
                opacity=0.7
            ))
            
            # Normal distribution curve
            if show_normal_curve:
                mean = data.mean()
                std = data.std()
                x_range = np.linspace(data.min(), data.max(), 100)
                y_normal = len(data) * (data.max() - data.min()) / bins * \
                          (1 / (std * np.sqrt(2 * np.pi))) * \
                          np.exp(-0.5 * ((x_range - mean) / std) ** 2)
                
                fig.add_trace(go.Scatter(
                    x=x_range,
                    y=y_normal,
                    name='Normal Distribution',
                    line=dict(color='red', width=2)
                ))
            
            # Add statistical annotations
            fig.add_vline(x=data.mean(), line_dash="dash", line_color="green", 
                         annotation_text=f"Mean: {data.mean():.2f}")
            fig.add_vline(x=data.median(), line_dash="dash", line_color="orange",
                         annotation_text=f"Median: {data.median():.2f}")
            
            fig.update_layout(
                title=title,
                xaxis_title=column,
                yaxis_title="Frequency",
                template=self.theme,
                height=600,
                showlegend=True
            )
            
            logger.info(f"Created histogram for {column}")
            return fig
            
        except Exception as e:
            logger.error(f"Error creating histogram: {e}")
            raise
    
    def create_correlation_heatmap(
        self,
        df: pd.DataFrame,
        title: str = "Correlation Matrix"
    ) -> go.Figure:
        """
        Interactive correlation heatmap
        
        Args:
            df: DataFrame (will select numeric columns)
            title: Plot title
        
        Returns:
            Plotly Figure
        """
        try:
            numeric_df = df.select_dtypes(include=[np.number])
            
            if len(numeric_df.columns) < 2:
                raise ValueError("At least 2 numeric columns required")
            
            corr_matrix = numeric_df.corr()
            
            fig = go.Figure(data=go.Heatmap(
                z=corr_matrix.values,
                x=corr_matrix.columns,
                y=corr_matrix.columns,
                colorscale='RdBu',
                zmid=0,
                text=corr_matrix.values,
                texttemplate='%{text:.2f}',
                textfont={"size": 10},
                colorbar=dict(title="Correlation")
            ))
            
            fig.update_layout(
                title=title,
                template=self.theme,
                height=600,
                width=700
            )
            
            logger.info("Created correlation heatmap")
            return fig
            
        except Exception as e:
            logger.error(f"Error creating heatmap: {e}")
            raise
    
    def create_boxplot(
        self,
        df: pd.DataFrame,
        column: str,
        group_by: Optional[str] = None,
        title: Optional[str] = None
    ) -> go.Figure:
        """
        Interactive box plot
        
        Args:
            df: DataFrame
            column: Column to plot
            group_by: Optional grouping column
            title: Plot title
        
        Returns:
            Plotly Figure
        """
        try:
            if title is None:
                title = f"Box Plot: {column}"
            
            if group_by:
                fig = px.box(
                    df,
                    x=group_by,
                    y=column,
                    title=title,
                    template=self.theme,
                    points="outliers"
                )
            else:
                fig = go.Figure()
                fig.add_trace(go.Box(
                    y=df[column],
                    name=column,
                    boxmean='sd',
                    marker_color='lightblue'
                ))
            
            fig.update_layout(
                title=title,
                yaxis_title=column,
                template=self.theme,
                height=600
            )
            
            logger.info(f"Created box plot for {column}")
            return fig
            
        except Exception as e:
            logger.error(f"Error creating box plot: {e}")
            raise
    
    def create_multi_line(
        self,
        df: pd.DataFrame,
        x_col: str,
        y_cols: List[str],
        title: str = "Multi-Line Chart"
    ) -> go.Figure:
        """
        Multi-line chart
        
        Args:
            df: DataFrame
            x_col: X-axis column
            y_cols: List of Y-axis columns
            title: Plot title
        
        Returns:
            Plotly Figure
        """
        try:
            fig = go.Figure()
            
            for col in y_cols:
                fig.add_trace(go.Scatter(
                    x=df[x_col],
                    y=df[col],
                    name=col,
                    mode='lines+markers'
                ))
            
            fig.update_layout(
                title=title,
                xaxis_title=x_col,
                yaxis_title="Value",
                template=self.theme,
                height=600,
                hovermode='x unified'
            )
            
            logger.info("Created multi-line chart")
            return fig
            
        except Exception as e:
            logger.error(f"Error creating multi-line chart: {e}")
            raise
    
    def create_bar_chart(
        self,
        df: pd.DataFrame,
        x_col: str,
        y_col: str,
        orientation: str = 'v',
        title: Optional[str] = None
    ) -> go.Figure:
        """
        Interactive bar chart
        
        Args:
            df: DataFrame
            x_col: X-axis column
            y_col: Y-axis column
            orientation: 'v' (vertical) or 'h' (horizontal)
            title: Plot title
        
        Returns:
            Plotly Figure
        """
        try:
            if title is None:
                title = f"{y_col} by {x_col}"
            
            fig = px.bar(
                df,
                x=x_col if orientation == 'v' else y_col,
                y=y_col if orientation == 'v' else x_col,
                orientation=orientation,
                title=title,
                template=self.theme,
                text_auto=True
            )
            
            fig.update_layout(height=600)
            
            logger.info(f"Created bar chart: {x_col} vs {y_col}")
            return fig
            
        except Exception as e:
            logger.error(f"Error creating bar chart: {e}")
            raise
    
    def create_dashboard_summary(
        self,
        df: pd.DataFrame,
        analysis_results: Dict
    ) -> go.Figure:
        """
        Create multi-panel dashboard with key metrics
        
        Args:
            df: DataFrame
            analysis_results: Analysis results dictionary
        
        Returns:
            Plotly Figure with subplots
        """
        try:
            # Create subplots
            fig = make_subplots(
                rows=2, cols=2,
                subplot_titles=(
                    'Data Quality Score',
                    'Missing Values',
                    'Top Correlations',
                    'Numeric Columns Distribution'
                ),
                specs=[
                    [{"type": "indicator"}, {"type": "bar"}],
                    [{"type": "bar"}, {"type": "box"}]
                ]
            )
            
            # 1. Data Quality Score (Gauge)
            quality_score = analysis_results.get('data_quality', {}).get('overall_score', 0)
            
            fig.add_trace(
                go.Indicator(
                    mode="gauge+number",
                    value=quality_score,
                    title={'text': "Quality Score"},
                    gauge={
                        'axis': {'range': [0, 100]},
                        'bar': {'color': "darkblue"},
                        'steps': [
                            {'range': [0, 60], 'color': "lightgray"},
                            {'range': [60, 80], 'color': "yellow"},
                            {'range': [80, 100], 'color': "lightgreen"}
                        ],
                        'threshold': {
                            'line': {'color': "red", 'width': 4},
                            'thickness': 0.75,
                            'value': 90
                        }
                    }
                ),
                row=1, col=1
            )
            
            # 2. Missing Values Bar Chart
            missing = analysis_results.get('missing_values', {}).get('columns_with_missing', {})
            if missing:
                missing_df = pd.DataFrame(list(missing.items()), columns=['Column', 'Missing'])
                missing_df = missing_df.sort_values('Missing', ascending=False).head(10)
                
                fig.add_trace(
                    go.Bar(
                        x=missing_df['Column'],
                        y=missing_df['Missing'],
                        marker_color='coral'
                    ),
                    row=1, col=2
                )
            
            # 3. Top Correlations
            top_corr = analysis_results.get('top_correlations', [])
            if top_corr:
                corr_df = pd.DataFrame(top_corr[:5])
                corr_df['pair'] = corr_df['col1'] + ' - ' + corr_df['col2']
                
                fig.add_trace(
                    go.Bar(
                        x=corr_df['correlation'],
                        y=corr_df['pair'],
                        orientation='h',
                        marker_color='skyblue'
                    ),
                    row=2, col=1
                )
            
            # 4. Distribution of first numeric column
            numeric_cols = analysis_results.get('numeric_columns', [])
            if numeric_cols:
                first_col = numeric_cols[0]
                
                fig.add_trace(
                    go.Box(
                        y=df[first_col],
                        name=first_col,
                        marker_color='lightgreen'
                    ),
                    row=2, col=2
                )
            
            fig.update_layout(
                title_text="Data Analysis Dashboard",
                showlegend=False,
                height=800,
                template=self.theme
            )
            
            logger.info("Created dashboard summary")
            return fig
            
        except Exception as e:
            logger.error(f"Error creating dashboard: {e}")
            raise