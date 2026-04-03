"""
Database CRUD operations
"""
from sqlalchemy.orm import Session
from sqlalchemy import desc
from typing import List, Optional, Dict
from datetime import datetime
import logging
from .models import User, Dataset, Query, SystemMetrics
from config.database import get_db
import bcrypt

logger = logging.getLogger(__name__)


class DatabaseOperations:
    """Database operations handler"""
    
    # ========== USER OPERATIONS ==========
    
    @staticmethod
    def create_user(username: str, email: str, password: str, is_admin: bool = False) -> User:
        """Create new user"""
        try:
            with get_db() as db:
                # Hash password
                password_hash = bcrypt.hashpw(password.encode('utf-8'), bcrypt.gensalt()).decode('utf-8')
                
                user = User(
                    username=username,
                    email=email,
                    password_hash=password_hash,
                    is_admin=is_admin
                )
                
                db.add(user)
                db.flush()
                
                logger.info(f"User created: {username}")
                return user
        
        except Exception as e:
            logger.error(f"Error creating user: {e}")
            raise
    
    @staticmethod
    def get_user_by_username(username: str) -> Optional[User]:
        """Get user by username"""
        try:
            with get_db() as db:
                return db.query(User).filter(User.username == username).first()
        except Exception as e:
            logger.error(f"Error fetching user: {e}")
            return None
    
    @staticmethod
    def get_user_dict(username: str) -> Optional[Dict]:
        """Get user data as dictionary (safe for session state)"""
        try:
            with get_db() as db:
                user = db.query(User).filter(User.username == username).first()
                if user:
                    return {
                        'id': user.id,
                        'username': user.username,
                        'email': user.email,
                        'is_admin': user.is_admin,
                        'is_active': user.is_active,
                        'created_at': user.created_at
                    }
                return None
        except Exception as e:
            logger.error(f"Error fetching user: {e}")
            return None
    
    @staticmethod
    def verify_password(username: str, password: str) -> bool:
        """Verify user password"""
        try:
            with get_db() as db:
                user = db.query(User).filter(User.username == username).first()
                if user:
                    # Access password_hash within session context
                    stored_hash = user.password_hash
                    return bcrypt.checkpw(password.encode('utf-8'), stored_hash.encode('utf-8'))
                return False
        except Exception as e:
            logger.error(f"Error verifying password: {e}")
            return False
    
    # ========== DATASET OPERATIONS ==========
    
    @staticmethod
    def create_dataset(
        user_id: str,
        filename: str,
        original_filename: str,
        file_type: str,
        file_size_mb: float,
        file_path: str,
        **kwargs
    ) -> Dict:
        """Create dataset record and return as dictionary"""
        try:
            with get_db() as db:
                dataset = Dataset(
                    user_id=user_id,
                    filename=filename,
                    original_filename=original_filename,
                    file_type=file_type,
                    file_size_mb=file_size_mb,
                    file_path=file_path,
                    **kwargs
                )
                
                db.add(dataset)
                db.flush()
                
                # Convert to dict before session closes
                dataset_dict = DatabaseOperations._dataset_to_dict(dataset)
                
                logger.info(f"Dataset created: {filename}")
                return dataset_dict
        
        except Exception as e:
            logger.error(f"Error creating dataset: {e}")
            raise
    
    @staticmethod
    def update_dataset(dataset_id: str, **kwargs) -> Optional[Dict]:
        """Update dataset record and return as dictionary"""
        try:
            with get_db() as db:
                dataset = db.query(Dataset).filter(Dataset.id == dataset_id).first()
                
                if dataset:
                    for key, value in kwargs.items():
                        setattr(dataset, key, value)
                    
                    dataset.updated_at = datetime.utcnow()
                    logger.info(f"Dataset updated: {dataset_id}")
                    
                    # Convert to dict before session closes
                    return DatabaseOperations._dataset_to_dict(dataset)
                
                return None
        
        except Exception as e:
            logger.error(f"Error updating dataset: {e}")
            return None
    
    @staticmethod
    def _dataset_to_dict(dataset: Dataset) -> Dict:
        """Convert Dataset ORM object to dictionary"""
        return {
            'id': dataset.id,
            'user_id': dataset.user_id,
            'filename': dataset.filename,
            'original_filename': dataset.original_filename,
            'file_type': dataset.file_type,
            'file_size_mb': dataset.file_size_mb,
            'file_path': dataset.file_path,
            'cleaned_file_path': dataset.cleaned_file_path,
            'total_rows': dataset.total_rows,
            'total_columns': dataset.total_columns,
            'column_names': dataset.column_names,
            'data_types': dataset.data_types,
            'analysis_results': dataset.analysis_results,
            'cleaning_report': dataset.cleaning_report,
            'vector_store_id': dataset.vector_store_id,
            'is_vectorized': dataset.is_vectorized,
            'status': dataset.status,
            'error_message': dataset.error_message,
            'created_at': dataset.created_at,
            'updated_at': dataset.updated_at
        }
    
    @staticmethod
    def get_user_datasets(user_id: str, limit: int = 50) -> List[Dict]:
        """Get all datasets for a user as dictionaries"""
        try:
            with get_db() as db:
                datasets = db.query(Dataset)\
                    .filter(Dataset.user_id == user_id)\
                    .order_by(desc(Dataset.created_at))\
                    .limit(limit)\
                    .all()
                return [DatabaseOperations._dataset_to_dict(d) for d in datasets]
        except Exception as e:
            logger.error(f"Error fetching datasets: {e}")
            return []
    
    @staticmethod
    def get_dataset_by_id(dataset_id: str) -> Optional[Dict]:
        """Get dataset by ID as dictionary"""
        try:
            with get_db() as db:
                dataset = db.query(Dataset).filter(Dataset.id == dataset_id).first()
                if dataset:
                    return DatabaseOperations._dataset_to_dict(dataset)
                return None
        except Exception as e:
            logger.error(f"Error fetching dataset: {e}")
            return None
    
    @staticmethod
    def delete_dataset(dataset_id: str) -> bool:
        """Delete dataset"""
        try:
            with get_db() as db:
                dataset = db.query(Dataset).filter(Dataset.id == dataset_id).first()
                
                if dataset:
                    db.delete(dataset)
                    logger.info(f"Dataset deleted: {dataset_id}")
                    return True
                
                return False
        
        except Exception as e:
            logger.error(f"Error deleting dataset: {e}")
            return False
    
    # ========== QUERY OPERATIONS ==========
    
    @staticmethod
    def create_query(
        user_id: str,
        dataset_id: str,
        question: str,
        answer: str,
        **kwargs
    ) -> Query:
        """Create query record"""
        try:
            with get_db() as db:
                query = Query(
                    user_id=user_id,
                    dataset_id=dataset_id,
                    question=question,
                    answer=answer,
                    **kwargs
                )
                
                db.add(query)
                db.flush()
                
                logger.info(f"Query created for dataset: {dataset_id}")
                return query
        
        except Exception as e:
            logger.error(f"Error creating query: {e}")
            raise
    
    @staticmethod
    def get_dataset_queries(dataset_id: str, limit: int = 50) -> List[Query]:
        """Get all queries for a dataset"""
        try:
            with get_db() as db:
                return db.query(Query)\
                    .filter(Query.dataset_id == dataset_id)\
                    .order_by(desc(Query.created_at))\
                    .limit(limit)\
                    .all()
        except Exception as e:
            logger.error(f"Error fetching queries: {e}")
            return []
    
    # ========== METRICS OPERATIONS ==========
    
    @staticmethod
    def log_metric(metric_name: str, metric_value: float, metadata: Optional[Dict] = None):
        """Log system metric"""
        try:
            with get_db() as db:
                metric = SystemMetrics(
                    metric_name=metric_name,
                    metric_value=metric_value,
                    metadata=metadata
                )
                
                db.add(metric)
        
        except Exception as e:
            logger.error(f"Error logging metric: {e}")