"""
Tests for AI components
"""
import pytest
from src.ai.vector_store import VectorStore
import pandas as pd


@pytest.fixture
def sample_df():
    return pd.DataFrame({
        'name': ['Alice', 'Bob', 'Charlie'],
        'age': [25, 30, 35],
        'salary': [50000, 60000, 70000]
    })


class TestVectorStore:
    """Test vector store functionality"""
    
    def test_initialization(self):
        vector_store = VectorStore(collection_name="test_collection")
        assert vector_store is not None
        assert vector_store.collection is not None
    
    def test_add_dataframe(self, sample_df):
        vector_store = VectorStore(collection_name="test_collection")
        
        chunks_added = vector_store.add_dataframe(
            sample_df,
            dataset_id="test_dataset_123",
            chunk_size=2
        )
        
        assert chunks_added > 0
    
    def test_search(self, sample_df):
        vector_store = VectorStore(collection_name="test_collection")
        
        # Add data
        vector_store.add_dataframe(sample_df, "test_dataset_456")
        
        # Search
        results = vector_store.search(
            query="What is the age?",
            dataset_id="test_dataset_456",
            n_results=3
        )
        
        assert len(results) > 0
    
    def test_delete_dataset(self, sample_df):
        vector_store = VectorStore(collection_name="test_collection")
        
        dataset_id = "test_dataset_to_delete"
        
        # Add and then delete
        vector_store.add_dataframe(sample_df, dataset_id)
        vector_store.delete_dataset(dataset_id)
        
        # Search should return empty
        results = vector_store.search("test query", dataset_id)
        assert len(results) == 0


# Run tests
if __name__ == "__main__":
    pytest.main([__file__, "-v"])