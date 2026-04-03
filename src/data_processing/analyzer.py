"""
Advanced data analyzer with comprehensive statistical analysis
"""
import pandas as pd
import numpy as np
from typing import Dict, List, Optional, Tuple
import logging

try:
    from scipy import stats
    SCIPY_AVAILABLE = True
except ImportError:
    SCIPY_AVAILABLE = False
    stats = None

try:
    from sklearn.preprocessing import StandardScaler
    from sklearn.decomposition import PCA
    SKLEARN_AVAILABLE = True
except ImportError:
    SKLEARN_AVAILABLE = False
    StandardScaler = None
    PCA = None

logger = logging.getLogger(__name__)


class DataAnalyzer:
    """Comprehensive data analysis engine"""
    
    def __init__(self):
        self.scaler = StandardScaler() if SKLEARN_AVAILABLE else None
    
    def analyze_complete(self, df: pd.DataFrame) -> Dict:
        """
        Complete analysis pipeline
        
        Args:
            df: Input DataFrame
        
        Returns:
            Comprehensive analysis results dictionary
        """
        logger.info("Starting complete data analysis...")
        
        analysis = {}
        
        # Basic information
        analysis['basic_info'] = self._basic_info(df)
        
        # Column types
        numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        categorical_cols = df.select_dtypes(include=['object', 'category']).columns.tolist()
        
        analysis['numeric_columns'] = numeric_cols
        analysis['categorical_columns'] = categorical_cols
        
        # Statistical analysis for numeric columns
        if numeric_cols:
            analysis['statistics'] = self._statistical_summary(df, numeric_cols)
            analysis['distribution_analysis'] = self._distribution_analysis(df, numeric_cols)
            
            # Correlation analysis
            if len(numeric_cols) > 1:
                analysis['correlation_matrix'] = self._correlation_analysis(df, numeric_cols)
                analysis['top_correlations'] = self._top_correlations(df, numeric_cols)
        
        # Categorical analysis
        if categorical_cols:
            analysis['categorical_summary'] = self._categorical_summary(df, categorical_cols)
        
        # Missing values analysis
        analysis['missing_values'] = self._missing_values_analysis(df)
        
        # Outlier detection
        if numeric_cols:
            analysis['outliers'] = self._outlier_detection(df, numeric_cols)
        
        # Uniqueness analysis
        analysis['uniqueness'] = self._uniqueness_analysis(df)
        
        # Data quality score
        analysis['data_quality'] = self._data_quality_score(df)
        
        # Feature importance (if applicable)
        if len(numeric_cols) > 2:
            analysis['pca_analysis'] = self._pca_analysis(df, numeric_cols)
        
        logger.info("Analysis complete!")
        
        return analysis
    
    def _basic_info(self, df: pd.DataFrame) -> Dict:
        """Extract basic dataset information"""
        return {
            'total_rows': int(df.shape[0]),
            'total_columns': int(df.shape[1]),
            'column_names': df.columns.tolist(),
            'dtypes': df.dtypes.astype(str).to_dict(),
            'memory_usage_mb': float(df.memory_usage(deep=True).sum() / 1024 / 1024),
            'duplicate_rows': int(df.duplicated().sum())
        }
    
    def _statistical_summary(self, df: pd.DataFrame, numeric_cols: List[str]) -> Dict:
        """Comprehensive statistical summary"""
        stats_dict = {}
        
        for col in numeric_cols:
            try:
                data = df[col].dropna()
                
                stats_dict[col] = {
                    'count': int(len(data)),
                    'mean': float(data.mean()),
                    'median': float(data.median()),
                    'mode': float(data.mode()[0]) if len(data.mode()) > 0 else None,
                    'std': float(data.std()),
                    'variance': float(data.var()),
                    'min': float(data.min()),
                    'max': float(data.max()),
                    'range': float(data.max() - data.min()),
                    'q25': float(data.quantile(0.25)),
                    'q50': float(data.quantile(0.50)),
                    'q75': float(data.quantile(0.75)),
                    'iqr': float(data.quantile(0.75) - data.quantile(0.25)),
                    'skewness': float(data.skew()),
                    'kurtosis': float(data.kurtosis()),
                    'cv': float((data.std() / data.mean()) * 100) if data.mean() != 0 else None  # Coefficient of variation
                }
            except Exception as e:
                logger.warning(f"Error analyzing column {col}: {e}")
                stats_dict[col] = None
        
        return stats_dict
    
    def _distribution_analysis(self, df: pd.DataFrame, numeric_cols: List[str]) -> Dict:
        """Analyze distribution characteristics"""
        distributions = {}
        
        for col in numeric_cols:
            try:
                data = df[col].dropna()
                
                # Normality test (Shapiro-Wilk)
                if SCIPY_AVAILABLE and len(data) >= 3 and len(data) <= 5000:
                    statistic, p_value = stats.shapiro(data)
                    is_normal = p_value > 0.05
                else:
                    statistic, p_value, is_normal = None, None, None
                
                distributions[col] = {
                    'is_normal': is_normal,
                    'normality_test_pvalue': float(p_value) if p_value else None,
                    'skewness_interpretation': self._interpret_skewness(data.skew()),
                    'kurtosis_interpretation': self._interpret_kurtosis(data.kurtosis())
                }
            except Exception as e:
                logger.warning(f"Distribution analysis failed for {col}: {e}")
                distributions[col] = None
        
        return distributions
    
    def _interpret_skewness(self, skew: float) -> str:
        """Interpret skewness value"""
        if abs(skew) < 0.5:
            return "Approximately symmetric"
        elif skew > 0.5:
            return "Right-skewed / Positive skew"
        else:
            return "Left-skewed / Negative skew"
    
    def _interpret_kurtosis(self, kurt: float) -> str:
        """Interpret kurtosis value"""
        if abs(kurt) < 0.5:
            return "Normal tails"
        elif kurt > 0.5:
            return "Heavy tails / Leptokurtic (more outliers)"
        else:
            return "Light tails / Platykurtic (fewer outliers)"
    
    def _correlation_analysis(self, df: pd.DataFrame, numeric_cols: List[str]) -> Dict:
        """Calculate correlation matrix"""
        try:
            corr_matrix = df[numeric_cols].corr()
            return corr_matrix.to_dict()
        except Exception as e:
            logger.error(f"Correlation analysis failed: {e}")
            return {}
    
    def _top_correlations(self, df: pd.DataFrame, numeric_cols: List[str], top_n: int = 15) -> List[Dict]:
        """Find top correlations"""
        try:
            corr_matrix = df[numeric_cols].corr()
            
            correlations = []
            
            for i in range(len(corr_matrix.columns)):
                for j in range(i+1, len(corr_matrix.columns)):
                    col1 = corr_matrix.columns[i]
                    col2 = corr_matrix.columns[j]
                    corr_value = corr_matrix.iloc[i, j]
                    
                    correlations.append({
                        'col1': col1,
                        'col2': col2,
                        'correlation': float(corr_value),
                        'abs_correlation': float(abs(corr_value)),
                        'strength': self._correlation_strength(corr_value),
                        'direction': 'positive' if corr_value > 0 else 'negative'
                    })
            
            # Sort by absolute correlation
            correlations.sort(key=lambda x: x['abs_correlation'], reverse=True)
            
            return correlations[:top_n]
        
        except Exception as e:
            logger.error(f"Top correlations failed: {e}")
            return []
    
    def _correlation_strength(self, value: float) -> str:
        """Determine correlation strength"""
        abs_val = abs(value)
        
        if abs_val >= 0.7:
            return "strong"
        elif abs_val >= 0.4:
            return "moderate"
        elif abs_val >= 0.2:
            return "weak"
        else:
            return "very weak"
    
    def _categorical_summary(self, df: pd.DataFrame, categorical_cols: List[str]) -> Dict:
        """Analyze categorical columns"""
        summary = {}
        
        for col in categorical_cols[:20]:  # Limit to first 20
            try:
                value_counts = df[col].value_counts()
                
                # Calculate entropy if scipy is available, otherwise use simple diversity measure
                if SCIPY_AVAILABLE:
                    entropy_value = float(stats.entropy(value_counts))
                else:
                    # Fallback: use normalized unique count as diversity measure
                    entropy_value = float(df[col].nunique() / len(df))
                
                summary[col] = {
                    'unique_count': int(df[col].nunique()),
                    'most_common': str(value_counts.index[0]),
                    'most_common_count': int(value_counts.iloc[0]),
                    'most_common_percentage': float((value_counts.iloc[0] / len(df)) * 100),
                    'top_5_values': value_counts.head(5).to_dict(),
                    'entropy': entropy_value  # Measure of diversity
                }
            except Exception as e:
                logger.warning(f"Categorical analysis failed for {col}: {e}")
                summary[col] = None
        
        return summary
    
    def _missing_values_analysis(self, df: pd.DataFrame) -> Dict:
        """Comprehensive missing values analysis"""
        missing = df.isnull().sum()
        total_cells = len(df) * len(df.columns)
        total_missing = missing.sum()
        
        return {
            'total_missing': int(total_missing),
            'missing_percentage': float((total_missing / total_cells) * 100),
            'columns_with_missing': missing[missing > 0].to_dict(),
            'columns_missing_percentage': {
                col: float((count / len(df)) * 100) 
                for col, count in missing[missing > 0].items()
            }
        }
    
    def _outlier_detection(self, df: pd.DataFrame, numeric_cols: List[str]) -> Dict:
        """Detect outliers using multiple methods"""
        outliers = {}
        
        for col in numeric_cols:
            try:
                data = df[col].dropna()
                
                # IQR method
                Q1 = data.quantile(0.25)
                Q3 = data.quantile(0.75)
                IQR = Q3 - Q1
                lower_bound = Q1 - 1.5 * IQR
                upper_bound = Q3 + 1.5 * IQR
                
                iqr_outliers = ((data < lower_bound) | (data > upper_bound)).sum()
                
                # Z-score method (if scipy available)
                if SCIPY_AVAILABLE:
                    z_scores = np.abs(stats.zscore(data))
                    z_outliers = (z_scores > 3).sum()
                else:
                    # Fallback: use standard deviation method
                    mean = data.mean()
                    std = data.std()
                    z_outliers = (np.abs((data - mean) / std) > 3).sum() if std > 0 else 0
                
                outliers[col] = {
                    'iqr_outliers': int(iqr_outliers),
                    'iqr_percentage': float((iqr_outliers / len(data)) * 100),
                    'zscore_outliers': int(z_outliers),
                    'zscore_percentage': float((z_outliers / len(data)) * 100),
                    'lower_bound': float(lower_bound),
                    'upper_bound': float(upper_bound)
                }
            except Exception as e:
                logger.warning(f"Outlier detection failed for {col}: {e}")
                outliers[col] = None
        
        return outliers
    
    def _uniqueness_analysis(self, df: pd.DataFrame) -> Dict:
        """Analyze uniqueness of each column"""
        uniqueness = {}
        
        for col in df.columns:
            unique_count = df[col].nunique()
            total_count = len(df[col])
            
            uniqueness[col] = {
                'unique_count': int(unique_count),
                'unique_percentage': float((unique_count / total_count) * 100),
                'is_unique_identifier': unique_count == total_count and total_count > 1
            }
        
        return uniqueness
    
    def _data_quality_score(self, df: pd.DataFrame) -> Dict:
        """Calculate overall data quality score"""
        # Factors: completeness, uniqueness, validity
        
        # Completeness (no missing values)
        completeness = (1 - (df.isnull().sum().sum() / (len(df) * len(df.columns)))) * 100
        
        # No duplicates
        no_duplicates = (1 - (df.duplicated().sum() / len(df))) * 100
        
        # Valid data types (numeric columns are actually numeric)
        # This is a simplified check
        validity = 100  # Assume valid after cleaning
        
        # Overall score (weighted average)
        overall_score = (completeness * 0.4 + no_duplicates * 0.3 + validity * 0.3)
        
        return {
            'overall_score': float(overall_score),
            'completeness_score': float(completeness),
            'no_duplicates_score': float(no_duplicates),
            'validity_score': float(validity),
            'grade': self._score_to_grade(overall_score)
        }
    
    def _score_to_grade(self, score: float) -> str:
        """Convert quality score to grade"""
        if score >= 90:
            return "A (Excellent)"
        elif score >= 80:
            return "B (Good)"
        elif score >= 70:
            return "C (Fair)"
        elif score >= 60:
            return "D (Poor)"
        else:
            return "F (Very Poor)"
    
    def _pca_analysis(self, df: pd.DataFrame, numeric_cols: List[str]) -> Dict:
        """Principal Component Analysis for feature importance"""
        if not SKLEARN_AVAILABLE:
            logger.warning("sklearn not available, PCA analysis skipped")
            return None
        
        try:
            # Prepare data
            data = df[numeric_cols].dropna()
            
            if len(data) < 2 or len(numeric_cols) < 2:
                return None
            
            # Standardize
            data_scaled = self.scaler.fit_transform(data)
            
            # PCA
            n_components = min(5, len(numeric_cols))
            pca = PCA(n_components=n_components)
            pca.fit(data_scaled)
            
            # Explained variance
            explained_variance = pca.explained_variance_ratio_
            cumulative_variance = np.cumsum(explained_variance)
            
            return {
                'n_components': n_components,
                'explained_variance_ratio': [float(x) for x in explained_variance],
                'cumulative_variance': [float(x) for x in cumulative_variance],
                'total_variance_explained': float(cumulative_variance[-1])
            }
        
        except Exception as e:
            logger.warning(f"PCA analysis failed: {e}")
            return None