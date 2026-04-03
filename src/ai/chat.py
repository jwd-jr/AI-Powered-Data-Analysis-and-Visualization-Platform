"""
AI Chat implementation with RAG
"""
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from typing import Optional, Dict, List, Tuple
import logging
import time
import json
import re
from tenacity import retry, stop_after_attempt, wait_exponential
from config.settings import settings
from .vector_store import VectorStore
from .prompts import RAG_PROMPT_TEMPLATE, VISUALIZATION_PROMPT, COLUMN_IDENTIFICATION_PROMPT

logger = logging.getLogger(__name__)


class AIChat:
    """
    AI Chat with RAG implementation
    Uses vector store for context retrieval
    """
    
    def __init__(self):
        self.settings = settings
        self.llm = None
        self.vector_store = VectorStore()
        self._initialize_llm()
    
    def _initialize_llm(self):
        """Initialize LLM with retry logic"""
        try:
            self.llm = ChatGroq(
                temperature=self.settings.TEMPERATURE,
                model_name=self.settings.MODEL_NAME,
                groq_api_key=self.settings.GROQ_API_KEY,
                timeout=30,
                max_retries=3
            )
            logger.info("Groq LLM initialized successfully")
        except Exception as e:
            logger.error(f"LLM initialization failed: {e}")
            raise
    
    def _is_greeting(self, question: str) -> bool:
        """Check if the question is a greeting or casual message"""
        question_lower = question.lower().strip()
        
        # Remove punctuation for comparison
        question_clean = re.sub(r'[^\w\s]', '', question_lower)
        
        # Common greetings and casual phrases
        greetings = [
            'hi', 'hello', 'hey', 'greetings', 'good morning', 'good afternoon',
            'good evening', 'howdy', 'hiya', 'whats up', 'wassup', 'sup',
            'yo', 'hola', 'bonjour'
        ]
        
        # Check if message is just a greeting (short and matches patterns)
        if len(question_clean.split()) <= 3:
            for greeting in greetings:
                if greeting in question_clean or question_clean in greeting:
                    return True
        
        return False
    
    def _get_greeting_response(self) -> str:
        """Generate a brief greeting response"""
        return """Hello! 👋 I'm your AI Data Analyst assistant. I can help you explore and analyze your dataset by answering questions about statistics, correlations, patterns, and insights. Feel free to ask me anything about your data!"""
    
    @retry(
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=2, max=10)
    )
    def ask_with_rag(
        self,
        question: str,
        dataset_id: str,
        analysis_results: Optional[Dict] = None
    ) -> Dict:
        """
        Ask question with RAG context retrieval
        
        Args:
            question: User question
            dataset_id: Dataset ID for context retrieval
            analysis_results: Optional pre-loaded analysis results
        
        Returns:
            Dict with answer, context, and metadata
        """
        start_time = time.time()
        
        try:
            # Check if it's just a greeting
            if self._is_greeting(question):
                response_time = (time.time() - start_time) * 1000
                return {
                    'answer': self._get_greeting_response(),
                    'context_chunks': [],
                    'columns_mentioned': [],
                    'visualization_suggestion': None,
                    'response_time_ms': response_time,
                    'model_used': 'greeting_handler'
                }
            
            # Step 1: Retrieve relevant context from vector store
            logger.info(f"Searching vector store for: {question[:50]}...")
            relevant_chunks = self.vector_store.search(
                query=question,
                dataset_id=dataset_id,
                n_results=5
            )
            
            # Step 2: Build context from retrieved chunks
            context_parts = []
            
            # Add retrieved chunks
            for i, chunk in enumerate(relevant_chunks):
                context_parts.append(f"Context {i+1}:\n{chunk['document']}\n")
            
            # Add analysis results if provided
            if analysis_results:
                context_parts.append("\nADDITIONAL ANALYSIS:\n")
                context_parts.append(self._format_analysis_results(analysis_results))
            
            context = "\n".join(context_parts)
            
            # Step 3: Generate answer using LLM
            logger.info("Generating AI response...")
            
            chain = RAG_PROMPT_TEMPLATE | self.llm
            
            response = chain.invoke({
                "context": context,
                "question": question
            })
            
            answer = response.content
            
            # Step 4: Identify columns mentioned (for visualization)
            columns_mentioned = self._extract_columns(
                question, 
                analysis_results.get('basic_info', {}).get('column_names', []) if analysis_results else []
            )
            
            # Step 5: Suggest visualization
            viz_suggestion = self._suggest_visualization(question, context, columns_mentioned)
            
            # Calculate response time
            response_time = (time.time() - start_time) * 1000
            
            result = {
                'answer': answer,
                'context_chunks': relevant_chunks,
                'columns_mentioned': columns_mentioned,
                'visualization_suggestion': viz_suggestion,
                'response_time_ms': response_time,
                'model_used': self.settings.MODEL_NAME
            }
            
            logger.info(f"Response generated in {response_time:.2f}ms")
            
            return result
            
        except Exception as e:
            logger.error(f"Error in ask_with_rag: {e}")
            raise
    
    def _format_analysis_results(self, analysis: Dict) -> str:
        """Format analysis results for context"""
        parts = []
        
        # Basic info
        if 'basic_info' in analysis:
            info = analysis['basic_info']
            parts.append(f"""
DATASET INFO:
- Rows: {info['total_rows']}
- Columns: {info['total_columns']}
- Column Names: {', '.join(info['column_names'])}
""")
        
        # Top correlations
        if 'top_correlations' in analysis:
            parts.append("\nTOP CORRELATIONS:")
            for corr in analysis['top_correlations'][:5]:
                strength = self._correlation_strength(corr['correlation'])
                parts.append(f"- {corr['col1']} ↔ {corr['col2']}: {corr['correlation']:.3f} ({strength})")
        
        # Statistics summary
        if 'statistics' in analysis:
            parts.append("\nKEY STATISTICS:")
            for col, stats in list(analysis['statistics'].items())[:5]:
                parts.append(f"- {col}: mean={stats['mean']:.2f}, median={stats['median']:.2f}, std={stats['std']:.2f}")
        
        return "\n".join(parts)
    
    def _correlation_strength(self, value: float) -> str:
        """Determine correlation strength"""
        abs_val = abs(value)
        direction = "positive" if value > 0 else "negative"
        
        if abs_val >= 0.7:
            return f"strong {direction} correlation"
        elif abs_val >= 0.4:
            return f"moderate {direction} correlation"
        else:
            return f"weak {direction} correlation"
    
    def _extract_columns(self, question: str, available_columns: List[str]) -> List[str]:
        """Extract column names mentioned in question"""
        mentioned = []
        
        question_lower = question.lower()
        
        for col in available_columns:
            col_lower = col.lower()
            # Check if column name is in question
            if col_lower in question_lower:
                mentioned.append(col)
            # Also check for partial matches (for multi-word columns)
            elif any(word in question_lower for word in col_lower.split('_')):
                mentioned.append(col)
        
        return mentioned
    
    def _suggest_visualization(
        self, 
        question: str, 
        context: str, 
        columns: List[str]
    ) -> Optional[Dict]:
        """
        Suggest appropriate visualization based on question
        
        Returns:
            Dict with viz_type and columns or None
        """
        try:
            question_lower = question.lower()
            
            # Pattern matching for common visualization needs
            if len(columns) >= 2 and any(word in question_lower for word in ['correlation', 'relation', 'relationship', 'compare']):
                return {
                    'type': 'scatter',
                    'columns': columns[:2]
                }
            
            elif len(columns) == 1 and any(word in question_lower for word in ['distribution', 'histogram', 'frequency']):
                return {
                    'type': 'histogram',
                    'columns': [columns[0]]
                }
            
            elif 'correlation' in question_lower and 'all' in question_lower:
                return {
                    'type': 'heatmap',
                    'columns': []
                }
            
            elif len(columns) == 1 and any(word in question_lower for word in ['outlier', 'boxplot', 'range']):
                return {
                    'type': 'boxplot',
                    'columns': [columns[0]]
                }
            
            else:
                return None
                
        except Exception as e:
            logger.error(f"Error suggesting visualization: {e}")
            return None
    
    def chat_without_rag(self, question: str, context: str) -> str:
        """
        Simple chat without RAG (for general questions)
        
        Args:
            question: User question
            context: Context string
        
        Returns:
            Answer string
        """
        try:
            prompt = ChatPromptTemplate.from_messages([
                ("system", "Tum ek helpful data analyst ho jo Roman Urdu/Hinglish mein baat karta hai. Simple aur clear jawab do."),
                ("human", f"Context: {context}\n\nQuestion: {question}")
            ])
            
            chain = prompt | self.llm
            response = chain.invoke({})
            
            return response.content
            
        except Exception as e:
            logger.error(f"Error in chat_without_rag: {e}")
            raise