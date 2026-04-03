"""
Advanced data cleaning with optimization for large datasets
"""
import pandas as pd
import numpy as np
from typing import Tuple, List, Dict
import logging

try:
    from scipy import stats
    SCIPY_AVAILABLE = True
except ImportError:
    SCIPY_AVAILABLE = False
    stats = None

logger = logging.getLogger(__name__)


class DataCleaner:
    """Advanced data cleaning with multiple strategies"""
    
    def __init__(self, strategy: str = "auto"):
        """
        Args:
            strategy: Cleaning strategy (auto, conservative, aggressive)
        """
        self.strategy = strategy
    
    def clean(self, df: pd.DataFrame) -> Tuple[pd.DataFrame, List[str]]:
        """
        Main cleaning pipeline
        
        Args:
            df: Input DataFrame
        
        Returns:
            Tuple of (cleaned_df, report)
        """
        report = []
        df_clean = df.copy()
        original_shape = df.shape
        
        # 1. Remove duplicates
        df_clean, dup_report = self._remove_duplicates(df_clean)
        report.extend(dup_report)
        
        # 2. Clean column names
        df_clean, col_report = self._clean_column_names(df_clean)
        report.extend(col_report)
        
        # 3. Handle missing values
        df_clean, miss_report = self._handle_missing_values(df_clean)
        report.extend(miss_report)
        
        # 4. Remove outliers
        df_clean, out_report = self._handle_outliers(df_clean)
        report.extend(out_report)
        
        # 5. Fix data types
        df_clean, type_report = self._fix_data_types(df_clean)
        report.extend(type_report)
        
        # 6. Remove constant columns
        df_clean, const_report = self._remove_constant_columns(df_clean)
        report.extend(const_report)
        
        # Summary
        final_shape = df_clean.shape
        report.append(f"\n{'='*50}")
        report.append(f"CLEANING SUMMARY:")
        report.append(f"Before: {original_shape[0]} rows × {original_shape[1]} columns")
        report.append(f"After:  {final_shape[0]} rows × {final_shape[1]} columns")
        report.append(f"Rows removed: {original_shape[0] - final_shape[0]}")
        report.append(f"Columns removed: {original_shape[1] - final_shape[1]}")
        report.append(f"{'='*50}")
        
        logger.info(f"Cleaning complete: {original_shape} → {final_shape}")
        
        return df_clean, report
    
    def _remove_duplicates(self, df: pd.DataFrame) -> Tuple[pd.DataFrame, List[str]]:
        """Remove duplicate rows"""
        report = []
        duplicates = df.duplicated().sum()
        
        if duplicates > 0:
            df = df.drop_duplicates()
            report.append(f"✅ Removed {duplicates} duplicate rows")
        else:
            report.append("✅ No duplicates found")
        
        return df, report
    
    def _clean_column_names(self, df: pd.DataFrame) -> Tuple[pd.DataFrame, List[str]]:
        """Clean and standardize column names"""
        report = []
        
        # Remove leading/trailing spaces
        df.columns = df.columns.str.strip()
        
        # Replace spaces with underscores
        df.columns = df.columns.str.replace(' ', '_')
        
        # Remove special characters
        df.columns = df.columns.str.replace('[^a-zA-Z0-9_]', '', regex=True)
        
        # Convert to lowercase (optional)
        # df.columns = df.columns.str.lower()
        
        report.append(f"✅ Cleaned {len(df.columns)} column names")
        
        return df, report
    
    def _handle_missing_values(self, df: pd.DataFrame) -> Tuple[pd.DataFrame, List[str]]:
        """Handle missing values intelligently"""
        report = []
        null_before = df.isnull().sum().sum()
        
        if null_before == 0:
            report.append("✅ No missing values found")
            return df, report
        
        cols_to_drop = []
        
        for col in df.columns:
            null_count = df[col].isnull().sum()
            null_pct = (null_count / len(df)) * 100
            
            if null_count == 0:
                continue
            
            # Drop column if >50% missing
            if null_pct > 50:
                cols_to_drop.append(col)
                report.append(f"⚠️ {col}: Dropped ({null_pct:.1f}% missing)")
                continue
            
            # Handle based on data type
            if df[col].dtype in ['float64', 'int64']:
                # Numeric: Use median (robust to outliers)
                fill_value = df[col].median()
                df[col].fillna(fill_value, inplace=True)
                report.append(f"✅ {col}: Filled {null_count} nulls with median ({fill_value:.2f})")
            
            else:
                # Categorical: Use mode or 'Unknown'
                mode_values = df[col].mode()
                fill_value = mode_values[0] if len(mode_values) > 0 else 'Unknown'
                df[col].fillna(fill_value, inplace=True)
                report.append(f"✅ {col}: Filled {null_count} nulls with mode ('{fill_value}')")
        
        # Drop high-missing columns
        if cols_to_drop:
            df.drop(columns=cols_to_drop, inplace=True)
        
        report.append(f"✅ Total {null_before} missing values handled")
        
        return df, report
    
    def _handle_outliers(self, df: pd.DataFrame) -> Tuple[pd.DataFrame, List[str]]:
        """Handle outliers using IQR method"""
        report = []
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        
        if len(numeric_cols) == 0:
            report.append("ℹ️ No numeric columns for outlier detection")
            return df, report
        
        total_outliers = 0
        
        for col in numeric_cols:
            Q1 = df[col].quantile(0.25)
            Q3 = df[col].quantile(0.75)
            IQR = Q3 - Q1
            
            lower_bound = Q1 - 1.5 * IQR
            upper_bound = Q3 + 1.5 * IQR
            
            outliers = ((df[col] < lower_bound) | (df[col] > upper_bound)).sum()
            
            if outliers > 0:
                # Cap outliers instead of removing
                df[col] = df[col].clip(lower=lower_bound, upper=upper_bound)
                total_outliers += outliers
        
        if total_outliers > 0:
            report.append(f"✅ Capped {total_outliers} outliers across {len(numeric_cols)} columns")
        else:
            report.append("✅ No outliers detected")
        
        return df, report
    
    def _fix_data_types(self, df: pd.DataFrame) -> Tuple[pd.DataFrame, List[str]]:
        """Optimize data types for memory efficiency"""
        report = []
        memory_before = df.memory_usage(deep=True).sum() / 1024 / 1024
        
        for col in df.columns:
            col_type = df[col].dtype
            
            # Convert object to category if low cardinality
            if col_type == 'object':
                num_unique = df[col].nunique()
                num_total = len(df[col])
                
                if num_unique / num_total < 0.5:
                    df[col] = df[col].astype('category')
            
            # Downcast numeric types
            elif col_type == 'float64':
                df[col] = pd.to_numeric(df[col], downcast='float')
            
            elif col_type == 'int64':
                df[col] = pd.to_numeric(df[col], downcast='integer')
        
        memory_after = df.memory_usage(deep=True).sum() / 1024 / 1024
        memory_saved = memory_before - memory_after
        
        if memory_saved > 0:
            report.append(f"✅ Optimized data types: Saved {memory_saved:.2f} MB")
        
        return df, report
    
    def _remove_constant_columns(self, df: pd.DataFrame) -> Tuple[pd.DataFrame, List[str]]:
        """Remove columns with only one unique value"""
        report = []
        constant_cols = [col for col in df.columns if df[col].nunique() == 1]
        
        if constant_cols:
            df.drop(columns=constant_cols, inplace=True)
            report.append(f"⚠️ Removed {len(constant_cols)} constant columns: {', '.join(constant_cols)}")
        else:
            report.append("✅ No constant columns found")
        
        return df, report