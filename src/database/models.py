"""
SQLAlchemy database models
"""
from sqlalchemy import Column, Integer, String, Text, DateTime, Float, Boolean, JSON, ForeignKey
from sqlalchemy.orm import relationship
from datetime import datetime
from config.database import Base
import uuid


class User(Base):
    """User model for multi-user support"""
    __tablename__ = "users"
    
    id = Column(String(36), primary_key=True, default=lambda: str(uuid.uuid4()))
    username = Column(String(100), unique=True, nullable=False, index=True)
    email = Column(String(255), unique=True, nullable=False, index=True)
    password_hash = Column(String(255), nullable=False)
    is_active = Column(Boolean, default=True)
    is_admin = Column(Boolean, default=False)
    created_at = Column(DateTime, default=datetime.utcnow)
    updated_at = Column(DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)
    
    # Relationships
    datasets = relationship("Dataset", back_populates="user", cascade="all, delete-orphan")
    queries = relationship("Query", back_populates="user", cascade="all, delete-orphan")


class Dataset(Base):
    """Dataset metadata storage"""
    __tablename__ = "datasets"
    
    id = Column(String(36), primary_key=True, default=lambda: str(uuid.uuid4()))
    user_id = Column(String(36), ForeignKey("users.id"), nullable=False)
    filename = Column(String(255), nullable=False)
    original_filename = Column(String(255), nullable=False)
    file_type = Column(String(50), nullable=False)
    file_size_mb = Column(Float, nullable=False)
    file_path = Column(String(500), nullable=False)
    cleaned_file_path = Column(String(500))
    
    # Metadata
    total_rows = Column(Integer)
    total_columns = Column(Integer)
    column_names = Column(JSON)
    data_types = Column(JSON)
    
    # Analysis results
    analysis_results = Column(JSON)
    cleaning_report = Column(JSON)
    
    # Vector store info
    vector_store_id = Column(String(100))
    is_vectorized = Column(Boolean, default=False)
    
    # Status
    status = Column(String(50), default="uploaded")  # uploaded, processing, ready, failed
    error_message = Column(Text)
    
    created_at = Column(DateTime, default=datetime.utcnow)
    updated_at = Column(DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)
    
    # Relationships
    user = relationship("User", back_populates="datasets")
    queries = relationship("Query", back_populates="dataset", cascade="all, delete-orphan")


class Query(Base):
    """Query history for each user and dataset"""
    __tablename__ = "queries"
    
    id = Column(String(36), primary_key=True, default=lambda: str(uuid.uuid4()))
    user_id = Column(String(36), ForeignKey("users.id"), nullable=False)
    dataset_id = Column(String(36), ForeignKey("datasets.id"), nullable=False)
    
    question = Column(Text, nullable=False)
    answer = Column(Text)
    context_used = Column(JSON)  # RAG context chunks
    
    # Performance metrics
    response_time_ms = Column(Float)
    tokens_used = Column(Integer)
    
    # Visualization
    visualization_type = Column(String(50))  # scatter, histogram, etc.
    visualization_data = Column(JSON)
    
    created_at = Column(DateTime, default=datetime.utcnow)
    
    # Relationships
    user = relationship("User", back_populates="queries")
    dataset = relationship("Dataset", back_populates="queries")


class SystemMetrics(Base):
    """System performance metrics"""
    __tablename__ = "system_metrics"
    
    id = Column(Integer, primary_key=True, autoincrement=True)
    metric_name = Column(String(100), nullable=False)
    metric_value = Column(Float, nullable=False)
    metric_metadata = Column(JSON)  # Renamed from 'metadata' to avoid SQLAlchemy conflict
    timestamp = Column(DateTime, default=datetime.utcnow, index=True)