"""
Multi-format file loader supporting CSV, Excel, PDF, and more
"""
import pandas as pd

# Make polars and python-docx optional
try:
    import polars as pl
    POLARS_AVAILABLE = True
except ImportError:
    POLARS_AVAILABLE = False
    pl = None

try:
    import docx
    DOCX_AVAILABLE = True  
except ImportError:
    DOCX_AVAILABLE = False
    docx = None

try:
    import PyPDF2
    PYPDF2_AVAILABLE = True
except ImportError:
    PYPDF2_AVAILABLE = False
    PyPDF2 = None

from pathlib import Path
from typing import Union, Optional, Dict
import logging
from config.settings import settings

logger = logging.getLogger(__name__)


class FileLoader:
    """Universal file loader with support for multiple formats"""
    
    SUPPORTED_FORMATS = {
        'csv': 'load_csv',
        'xlsx': 'load_excel',
        'xls': 'load_excel',
        'pdf': 'load_pdf',
        'txt': 'load_text',
        'docx': 'load_docx'
    }
    
    def __init__(self, use_polars: bool = False):
        """
        Args:
            use_polars: Use Polars instead of Pandas for better performance
        """
        self.use_polars = use_polars and POLARS_AVAILABLE
        if use_polars and not POLARS_AVAILABLE:
            logger.warning("Polars requested but not available, falling back to Pandas")
    
    def load(self, file_path: Union[str, Path]) -> Optional[pd.DataFrame]:
        """
        Universal loader - automatically detects file type
        
        Args:
            file_path: Path to file
        
        Returns:
            DataFrame or None
        """
        file_path = Path(file_path)
        
        if not file_path.exists():
            raise FileNotFoundError(f"File not found: {file_path}")
        
        extension = file_path.suffix[1:].lower()
        
        if extension not in self.SUPPORTED_FORMATS:
            raise ValueError(f"Unsupported format: {extension}")
        
        loader_method = getattr(self, self.SUPPORTED_FORMATS[extension])
        
        try:
            logger.info(f"Loading file: {file_path.name} ({extension})")
            return loader_method(file_path)
        except Exception as e:
            logger.error(f"Error loading {file_path.name}: {e}")
            raise
    
    def load_csv(self, file_path: Path) -> pd.DataFrame:
        """Load CSV file with automatic encoding detection"""
        # Try different encodings
        encodings = ['utf-8', 'latin-1', 'iso-8859-1', 'cp1252']
        
        for encoding in encodings:
            try:
                if self.use_polars:
                    df_polars = pl.read_csv(file_path, encoding=encoding)
                    return df_polars.to_pandas()
                else:
                    return pd.read_csv(file_path, encoding=encoding)
            except UnicodeDecodeError:
                continue
        
        raise ValueError("Could not decode CSV file with any encoding")
    
    def load_excel(self, file_path: Path) -> pd.DataFrame:
        """Load Excel file (supports multiple sheets)"""
        try:
            # Read all sheets
            excel_file = pd.ExcelFile(file_path)
            
            if len(excel_file.sheet_names) == 1:
                # Single sheet
                return pd.read_excel(file_path, sheet_name=0)
            else:
                # Multiple sheets - combine karo ya pehli sheet lo
                logger.info(f"Multiple sheets found: {excel_file.sheet_names}")
                logger.info("Loading first sheet only")
                return pd.read_excel(file_path, sheet_name=0)
                
        except Exception as e:
            logger.error(f"Excel load error: {e}")
            raise
    
    def load_pdf(self, file_path: Path) -> pd.DataFrame:
        """
        Extract text from PDF and convert to DataFrame
        Note: For tabular data in PDFs, use tabula-py (optional)
        """
        if not PYPDF2_AVAILABLE:
            logger.warning("PyPDF2 is not installed. PDF loading is disabled.")
            raise ImportError("PyPDF2 is required for PDF loading. Install it with: pip install PyPDF2")
        
        text_content = []
        
        try:
            with open(file_path, 'rb') as file:
                pdf_reader = PyPDF2.PdfReader(file)
                
                for page_num in range(len(pdf_reader.pages)):
                    page = pdf_reader.pages[page_num]
                    text = page.extract_text()
                    text_content.append({
                        'page': page_num + 1,
                        'text': text.strip()
                    })
            
            # Convert to DataFrame
            df = pd.DataFrame(text_content)
            logger.info(f"Extracted {len(df)} pages from PDF")
            
            return df
            
        except Exception as e:
            logger.error(f"PDF extraction error: {e}")
            raise
    
    def load_text(self, file_path: Path) -> pd.DataFrame:
        """Load plain text file"""
        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                lines = f.readlines()
            
            df = pd.DataFrame({
                'line_number': range(1, len(lines) + 1),
                'text': [line.strip() for line in lines]
            })
            
            return df
            
        except Exception as e:
            logger.error(f"Text file load error: {e}")
            raise
    
    def load_docx(self, file_path: Path) -> pd.DataFrame:
        """Load Word document"""
        try:
            if not DOCX_AVAILABLE:
                logger.error("python-docx not installed, cannot load DOCX files")
                raise ImportError("python-docx is required for loading DOCX files")
            
            doc = docx.Document(file_path)
            
            paragraphs = []
            for i, para in enumerate(doc.paragraphs):
                if para.text.strip():
                    paragraphs.append({
                        'paragraph': i + 1,
                        'text': para.text.strip()
                    })
            
            df = pd.DataFrame(paragraphs)
            logger.info(f"Extracted {len(df)} paragraphs from DOCX")
            
            return df
            
        except Exception as e:
            logger.error(f"DOCX load error: {e}")
            raise
    
    def get_file_info(self, file_path: Union[str, Path]) -> Dict:
        """Get file metadata"""
        file_path = Path(file_path)
        
        return {
            'filename': file_path.name,
            'extension': file_path.suffix[1:].lower(),
            'size_mb': file_path.stat().st_size / (1024 * 1024),
            'exists': file_path.exists()
        }