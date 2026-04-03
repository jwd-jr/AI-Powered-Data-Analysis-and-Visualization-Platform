"""
Unit tests for data processing
"""
import pytest
import pandas as pd
import numpy as np
from src.data_processing.cleaner import DataCleaner
from src.data_processing.analyzer import DataAnalyzer


@pytest.fixture
def sample_dataframe():
    """Create sample DataFrame for testing"""
    return pd.DataFrame({
        'age': [25, 30, np.nan, 40, 35, 28, 100],  # Has null and outlier
        'salary': [50000, 60000, 70000, 80000, 75000, 65000, 55000],
        'name': ['Alice', 'Bob', 'Charlie', 'David', 'Eve', 'Frank', 'Alice'],  # Has duplicate
        'category': ['A', 'B', 'A', 'B', 'A', None, 'C']  # Has null
    })


class TestDataCleaner:
    """Test data cleaning functionality"""
    
    def test_remove_duplicates(self, sample_dataframe):
        cleaner = DataCleaner()
        df_clean, report = cleaner.clean(sample_dataframe)
        
        # Should remove 1 duplicate
        assert len(df_clean) < len(sample_dataframe)
        assert "duplicate" in str(report).lower()
    
    def test_handle_missing_values(self, sample_dataframe):
        cleaner = DataCleaner()
        df_clean, report = cleaner.clean(sample_dataframe)
        
        # Should have no nulls after cleaning
        assert df_clean.isnull().sum().sum() == 0
    
    def test_outlier_handling(self, sample_dataframe):
        cleaner = DataCleaner()
        df_clean, report = cleaner.clean(sample_dataframe)
        
        # Outlier (100) should be capped
        assert df_clean['age'].max() < 100
    
    def test_column_name_cleaning(self):
        df = pd.DataFrame({
            'Column With Spaces': [1, 2, 3],
            'Column@Special#Chars': [4, 5, 6]
        })
        
        cleaner = DataCleaner()
        df_clean, _ = cleaner.clean(df)
        
        # Column names should be cleaned
        assert 'Column_With_Spaces' in df_clean.columns
        assert '@' not in ''.join(df_clean.columns)


class TestDataAnalyzer:
    """Test data analysis functionality"""
    
    def test_basic_info(self, sample_dataframe):
        analyzer = DataAnalyzer()
        analysis = analyzer.analyze_complete(sample_dataframe)
        
        assert 'basic_info' in analysis
        assert analysis['basic_info']['total_rows'] == len(sample_dataframe)
        assert analysis['basic_info']['total_columns'] == len(sample_dataframe.columns)
    
    def test_statistical_summary(self, sample_dataframe):
        analyzer = DataAnalyzer()
        analysis = analyzer.analyze_complete(sample_dataframe)
        
        assert 'statistics' in analysis
        assert 'age' in analysis['statistics']
        assert 'mean' in analysis['statistics']['age']
        assert 'median' in analysis['statistics']['age']
    
    def test_correlation_analysis(self, sample_dataframe):
        analyzer = DataAnalyzer()
        analysis = analyzer.analyze_complete(sample_dataframe)
        
        # Should have correlation matrix for numeric columns
        if len(sample_dataframe.select_dtypes(include=[np.number]).columns) > 1:
            assert 'correlation_matrix' in analysis
    
    def test_data_quality_score(self, sample_dataframe):
        analyzer = DataAnalyzer()
        analysis = analyzer.analyze_complete(sample_dataframe)
        
        assert 'data_quality' in analysis
        assert 'overall_score' in analysis['data_quality']
        assert 0 <= analysis['data_quality']['overall_score'] <= 100


# Run tests
if __name__ == "__main__":
    pytest.main([__file__, "-v"])