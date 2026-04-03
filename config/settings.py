"""
Application configuration using Pydantic Settings
"""
from pydantic_settings import BaseSettings
from pydantic import Field, validator
from typing import List
import os


class Settings(BaseSettings):
    """Application settings"""
    
    # App Info
    APP_NAME: str = Field(default="Enterprise Data Analyst")
    APP_VERSION: str = Field(default="1.0.0")
    DEBUG: bool = Field(default=False)
    SECRET_KEY: str = Field(...)
    
    # API Keys
    GROQ_API_KEY: str = Field(...)
    OPENAI_API_KEY: str = Field(default="")
    
    # Database
    DATABASE_URL: str = Field(...)
    REDIS_URL: str = Field(default="redis://localhost:6379/0")
    
    # File Upload Settings
    MAX_FILE_SIZE_MB: int = Field(default=500)
    ALLOWED_EXTENSIONS: str = Field(default="csv,xlsx,xls,pdf,txt")
    UPLOAD_DIR: str = Field(default="./data/uploads")
    PROCESSED_DIR: str = Field(default="./data/processed")
    
    # AI Settings
    MODEL_NAME: str = Field(default="llama-3.3-70b-versatile")
    EMBEDDING_MODEL: str = Field(default="sentence-transformers/all-MiniLM-L6-v2")
    TEMPERATURE: float = Field(default=0.0)
    MAX_TOKENS: int = Field(default=4096)
    
    # Rate Limiting
    RATE_LIMIT_CALLS: int = Field(default=30)
    RATE_LIMIT_WINDOW: int = Field(default=60)
    
    # Vector Store
    VECTOR_DB_TYPE: str = Field(default="chromadb")
    VECTOR_DB_PATH: str = Field(default="./data/vector_db")
    
    # Cache
    CACHE_TTL: int = Field(default=3600)
    ENABLE_CACHE: bool = Field(default=True)
    
    # Data Processing
    MAX_ROWS_PANDAS: int = Field(default=1_000_000)
    CHUNK_SIZE: int = Field(default=10_000)
    
    # Logging
    LOG_LEVEL: str = Field(default="INFO")
    LOG_FILE: str = Field(default="./logs/app.log")
    
    @validator("ALLOWED_EXTENSIONS")
    def parse_extensions(cls, v):
        """Convert comma-separated string to list"""
        return [ext.strip() for ext in v.split(",")]
    
    class Config:
        env_file = ".env"
        case_sensitive = True


# Global settings instance
settings = Settings()


# Create directories if they don't exist
os.makedirs(settings.UPLOAD_DIR, exist_ok=True)
os.makedirs(settings.PROCESSED_DIR, exist_ok=True)
os.makedirs(settings.VECTOR_DB_PATH, exist_ok=True)
os.makedirs("./logs", exist_ok=True)