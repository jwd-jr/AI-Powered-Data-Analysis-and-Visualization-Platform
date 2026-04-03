"""
Vector store implementation for RAG (FAISS-based, ChromaDB optional)
"""
import pandas as pd
import numpy as np
from typing import List, Dict, Optional, Tuple
import logging
from pathlib import Path
from config.settings import settings
import json
import pickle
import os

logger = logging.getLogger(__name__)

# Make chromadb and sentence_transformers imports optional
try:
    import chromadb
    from chromadb.config import Settings as ChromaSettings
    CHROMADB_AVAILABLE = True
except ImportError:
    CHROMADB_AVAILABLE = False
    logger.warning("ChromaDB not available, using FAISS fallback")

try:
    from sentence_transformers import SentenceTransformer
    SENTENCE_TRANSFORMERS_AVAILABLE = True
except ImportError:
    SENTENCE_TRANSFORMERS_AVAILABLE = False
    logger.warning("sentence-transformers not available, using basic embeddings")


class VectorStore:
    """
    Vector store for RAG implementation
    Stores data embeddings for semantic search
    Supports ChromaDB (if available) or FAISS fallback
    """
    
    def __init__(self, collection_name: str = "dataset_embeddings"):
        """
        Initialize vector store
        
        Args:
            collection_name: Name of the collection
        """
        self.collection_name = collection_name
        self.use_chromadb = CHROMADB_AVAILABLE and settings.VECTOR_DB_TYPE == "chromadb"
        
        if self.use_chromadb:
            # Initialize ChromaDB
            self.client = chromadb.PersistentClient(
                path=settings.VECTOR_DB_PATH,
                settings=ChromaSettings(
                    anonymized_telemetry=False,
                    allow_reset=True
                )
            )
            
            # Get or create collection
            try:
                self.collection = self.client.get_collection(name=collection_name)
                logger.info(f"Loaded existing collection: {collection_name}")
            except:
                self.collection = self.client.create_collection(
                    name=collection_name,
                    metadata={"hnsw:space": "cosine"}
                )
                logger.info(f"Created new collection: {collection_name}")
        else:
            # Use FAISS fallback
            logger.info("Using FAISS fallback for vector storage")
            self.collection = None  # No collection when using FAISS
            self.faiss_index = None
            self.faiss_metadata = {}
            self.faiss_path = Path(settings.VECTOR_DB_PATH) / f"{collection_name}.faiss"
            self.metadata_path = Path(settings.VECTOR_DB_PATH) / f"{collection_name}_metadata.pkl"
            self._load_faiss_index()
        
        # Initialize embedding model
        if SENTENCE_TRANSFORMERS_AVAILABLE:
            logger.info(f"Loading embedding model: {settings.EMBEDDING_MODEL}")
            self.embedding_model = SentenceTransformer(settings.EMBEDDING_MODEL)
            logger.info("Embedding model loaded successfully")
        else:
            logger.warning("Using basic hash-based embeddings (sentence-transformers not available)")
            self.embedding_model = None
    
    def _load_faiss_index(self):
        """Load FAISS index from disk if it exists"""
        if self.faiss_path.exists():
            try:
                import faiss
                self.faiss_index = faiss.read_index(str(self.faiss_path))
                with open(self.metadata_path, 'rb') as f:
                    self.faiss_metadata = pickle.load(f)
                logger.info(f"Loaded FAISS index from {self.faiss_path}")
            except Exception as e:
                logger.error(f"Error loading FAISS index: {e}")
                self.faiss_index = None
                self.faiss_metadata = {}
    
    def _save_faiss_index(self):
        """Save FAISS index to disk"""
        if self.faiss_index is not None:
            try:
                import faiss
                Path(settings.VECTOR_DB_PATH).mkdir(parents=True, exist_ok=True)
                faiss.write_index(self.faiss_index, str(self.faiss_path))
                with open(self.metadata_path, 'wb') as f:
                    pickle.dump(self.faiss_metadata, f)
                logger.info(f"Saved FAISS index to {self.faiss_path}")
            except Exception as e:
                logger.error(f"Error saving FAISS index: {e}")
    
    def _create_embeddings(self, texts: List[str]) -> np.ndarray:
        """Create embeddings for texts"""
        if self.embedding_model is not None:
            return self.embedding_model.encode(texts)
        else:
            # Fallback: simple hash-based embeddings
            embeddings = []
            for text in texts:
                # Create a deterministic embedding from text hash
                text_hash = hash(text)
                vec = np.array([float((text_hash >> i) & 0xFF) for i in range(384)])
                vec = vec / np.linalg.norm(vec)  # Normalize
                embeddings.append(vec)
            return np.array(embeddings)
    
    def add_dataframe(
        self, 
        df: pd.DataFrame, 
        dataset_id: str,
        chunk_size: int = 5
    ) -> int:
        """
        Add DataFrame to vector store
        Creates embeddings for each row or chunk of rows
        
        Args:
            df: Input DataFrame
            dataset_id: Unique dataset identifier
            chunk_size: Number of rows per chunk
        
        Returns:
            Number of chunks added
        """
        try:
            documents = []
            metadatas = []
            ids = []
            
            # Convert DataFrame to text chunks
            for i in range(0, len(df), chunk_size):
                chunk = df.iloc[i:i+chunk_size]
                
                # Create text representation
                text_parts = []
                for idx, row in chunk.iterrows():
                    row_text = ", ".join([f"{col}: {val}" for col, val in row.items()])
                    text_parts.append(row_text)
                
                chunk_text = "\n".join(text_parts)
                
                # Metadata
                metadata = {
                    "dataset_id": dataset_id,
                    "chunk_index": i // chunk_size,
                    "row_start": i,
                    "row_end": min(i + chunk_size, len(df)),
                    "columns": json.dumps(df.columns.tolist())
                }
                
                # Unique ID
                chunk_id = f"{dataset_id}_chunk_{i // chunk_size}"
                
                documents.append(chunk_text)
                metadatas.append(metadata)
                ids.append(chunk_id)
            
            # Add to collection
            if self.use_chromadb:
                self.collection.add(
                    documents=documents,
                    metadatas=metadatas,
                    ids=ids
                )
            else:
                # FAISS fallback
                import faiss
                embeddings = self._create_embeddings(documents)
                
                if self.faiss_index is None:
                    # Create new index
                    dimension = embeddings.shape[1]
                    self.faiss_index = faiss.IndexFlatL2(dimension)
                
                # Add embeddings
                self.faiss_index.add(embeddings.astype('float32'))
                
                # Store metadata
                base_idx = len(self.faiss_metadata)
                for i, (doc, meta, doc_id) in enumerate(zip(documents, metadatas, ids)):
                    self.faiss_metadata[base_idx + i] = {
                        'id': doc_id,
                        'document': doc,
                        'metadata': meta
                    }
                
                self._save_faiss_index()
            
            logger.info(f"Added {len(documents)} chunks to vector store for dataset {dataset_id}")
            return len(documents)
            
        except Exception as e:
            logger.error(f"Error adding dataframe to vector store: {e}")
            raise
    
    def add_analysis_results(
        self,
        analysis_results: Dict,
        dataset_id: str
    ):
        """
        Add analysis results to vector store for semantic search
        
        Args:
            analysis_results: Analysis dictionary
            dataset_id: Dataset identifier
        """
        try:
            documents = []
            metadatas = []
            ids = []
            
            # Basic info
            if 'basic_info' in analysis_results:
                info = analysis_results['basic_info']
                text = f"""
Dataset Information:
Total Rows: {info['total_rows']}
Total Columns: {info['total_columns']}
Column Names: {', '.join(info['column_names'])}
Memory Usage: {info.get('memory_usage_mb', 0):.2f} MB
"""
                documents.append(text)
                metadatas.append({
                    "dataset_id": dataset_id,
                    "type": "basic_info"
                })
                ids.append(f"{dataset_id}_basic_info")
            
            # Statistics
            if 'statistics' in analysis_results:
                for col, stats in analysis_results['statistics'].items():
                    text = f"""
Column: {col}
Mean: {stats['mean']:.2f}
Median: {stats['median']:.2f}
Std Dev: {stats['std']:.2f}
Min: {stats['min']:.2f}
Max: {stats['max']:.2f}
Q25: {stats['q25']:.2f}
Q75: {stats['q75']:.2f}
Skewness: {stats.get('skewness', 0):.2f}
Kurtosis: {stats.get('kurtosis', 0):.2f}
"""
                    documents.append(text)
                    metadatas.append({
                        "dataset_id": dataset_id,
                        "type": "statistics",
                        "column": col
                    })
                    ids.append(f"{dataset_id}_stats_{col}")
            
            # Correlations
            if 'top_correlations' in analysis_results:
                for i, corr in enumerate(analysis_results['top_correlations'][:10]):
                    text = f"""
Correlation between {corr['col1']} and {corr['col2']}: {corr['correlation']:.3f}
Strength: {'Strong' if abs(corr['correlation']) > 0.7 else 'Moderate' if abs(corr['correlation']) > 0.4 else 'Weak'}
Direction: {'Positive' if corr['correlation'] > 0 else 'Negative'}
"""
                    documents.append(text)
                    metadatas.append({
                        "dataset_id": dataset_id,
                        "type": "correlation",
                        "col1": corr['col1'],
                        "col2": corr['col2'],
                        "value": corr['correlation']
                    })
                    ids.append(f"{dataset_id}_corr_{i}")
            
            # Add to collection
            if documents:
                if self.use_chromadb:
                    self.collection.add(
                        documents=documents,
                        metadatas=metadatas,
                        ids=ids
                    )
                else:
                    # FAISS fallback
                    import faiss
                    embeddings = self._create_embeddings(documents)
                    
                    if self.faiss_index is None:
                        # Create new index
                        dimension = embeddings.shape[1]
                        self.faiss_index = faiss.IndexFlatL2(dimension)
                    
                    # Add embeddings
                    self.faiss_index.add(embeddings.astype('float32'))
                    
                    # Store metadata
                    base_idx = len(self.faiss_metadata)
                    for i, (doc, meta, doc_id) in enumerate(zip(documents, metadatas, ids)):
                        self.faiss_metadata[base_idx + i] = {
                            'id': doc_id,
                            'document': doc,
                            'metadata': meta
                        }
                    
                    self._save_faiss_index()
                
                logger.info(f"Added {len(documents)} analysis results to vector store")
        
        except Exception as e:
            logger.error(f"Error adding analysis results: {e}")
            raise
    
    def search(
        self,
        query: str,
        dataset_id: str,
        n_results: int = 5
    ) -> List[Dict]:
        """
        Semantic search in vector store
        
        Args:
            query: Search query
            dataset_id: Dataset to search in
            n_results: Number of results
        
        Returns:
            List of relevant documents with metadata
        """
        try:
            if self.use_chromadb:
                # Search using ChromaDB
                results = self.collection.query(
                    query_texts=[query],
                    n_results=n_results,
                    where={"dataset_id": dataset_id}
                )
                
                # Format results
                formatted_results = []
                
                if results['documents'] and len(results['documents'][0]) > 0:
                    for i in range(len(results['documents'][0])):
                        formatted_results.append({
                            'document': results['documents'][0][i],
                            'metadata': results['metadatas'][0][i],
                            'distance': results['distances'][0][i] if 'distances' in results else None
                        })
            else:
                # Search using FAISS
                formatted_results = []
                
                if self.faiss_index is None or len(self.faiss_metadata) == 0:
                    logger.warning("FAISS index is empty")
                    return []
                
                # Create query embedding
                query_embedding = self._create_embeddings([query])[0]
                
                # Search
                import faiss
                distances, indices = self.faiss_index.search(
                    query_embedding.reshape(1, -1).astype('float32'),
                    min(n_results * 2, len(self.faiss_metadata))  # Get more results to filter by dataset_id
                )
                
                # Filter by dataset_id and format results
                for dist, idx in zip(distances[0], indices[0]):
                    if idx < len(self.faiss_metadata):
                        meta_entry = self.faiss_metadata[idx]
                        if meta_entry['metadata'].get('dataset_id') == dataset_id:
                            formatted_results.append({
                                'document': meta_entry['document'],
                                'metadata': meta_entry['metadata'],
                                'distance': float(dist)
                            })
                            if len(formatted_results) >= n_results:
                                break
            
            logger.info(f"Found {len(formatted_results)} relevant chunks for query")
            return formatted_results
            
        except Exception as e:
            logger.error(f"Search error: {e}")
            return []
    
    def delete_dataset(self, dataset_id: str):
        """Delete all embeddings for a dataset"""
        try:
            if self.use_chromadb:
                # Get all IDs for this dataset
                results = self.collection.get(
                    where={"dataset_id": dataset_id}
                )
                
                if results['ids']:
                    self.collection.delete(ids=results['ids'])
                    logger.info(f"Deleted {len(results['ids'])} chunks for dataset {dataset_id}")
            else:
                # FAISS: Remove entries from metadata and rebuild index
                deleted_count = 0
                new_metadata = {}
                new_idx = 0
                
                for idx, entry in self.faiss_metadata.items():
                    if entry['metadata'].get('dataset_id') != dataset_id:
                        new_metadata[new_idx] = entry
                        new_idx += 1
                    else:
                        deleted_count += 1
                
                if deleted_count > 0:
                    self.faiss_metadata = new_metadata
                    # Rebuild index
                    if len(self.faiss_metadata) > 0:
                        documents = [entry['document'] for entry in self.faiss_metadata.values()]
                        embeddings = self._create_embeddings(documents)
                        
                        import faiss
                        dimension = embeddings.shape[1]
                        self.faiss_index = faiss.IndexFlatL2(dimension)
                        self.faiss_index.add(embeddings.astype('float32'))
                    else:
                        self.faiss_index = None
                    
                    self._save_faiss_index()
                    logger.info(f"Deleted {deleted_count} chunks for dataset {dataset_id}")
        
        except Exception as e:
            logger.error(f"Error deleting dataset: {e}")
            raise
    
    def get_collection_stats(self) -> Dict:
        """Get collection statistics"""
        try:
            if self.use_chromadb:
                count = self.collection.count()
            else:
                count = len(self.faiss_metadata)
            
            return {
                "total_documents": count,
                "collection_name": self.collection_name
            }
        except Exception as e:
            logger.error(f"Error getting stats: {e}")
            return {}