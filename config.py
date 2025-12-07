"""
Configuration settings for Local Notebook RAG System
"""
import os
from pathlib import Path

# Base paths
BASE_DIR = Path(__file__).parent
DATA_DIR = BASE_DIR / "data"
VECTOR_DB_DIR = DATA_DIR / "vectordb"
UPLOADS_DIR = DATA_DIR / "uploads"

# Create directories if not exist
DATA_DIR.mkdir(exist_ok=True)
VECTOR_DB_DIR.mkdir(exist_ok=True)
UPLOADS_DIR.mkdir(exist_ok=True)

# Embedding model configuration
EMBEDDING_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
EMBEDDING_DEVICE = "cpu"  # Use CPU for inference

# Chunking configuration
CHUNK_SIZE = 512  # tokens
CHUNK_OVERLAP = 50  # tokens
SEPARATORS = ["\n\n", "\n", ". ", " ", ""]

# Vector DB configuration
COLLECTION_NAME = "technical_docs"
TOP_K_RESULTS = 5  # Number of similar chunks to retrieve

# Context formatting
CONTEXT_TEMPLATE = """
=== RELEVANT CONTEXT FROM DOCUMENTATION ===

{context}

=== END OF CONTEXT ===

Use the above context to answer the following question. If the context doesn't contain relevant information, say so.

Question: {query}
"""

# RAG Proxy configuration
PROXY_HOST = "127.0.0.1"
PROXY_PORT = 8000

# GaussO (Samsung) LLM configuration
# Update this to your actual GaussO endpoint
GAUSSO_BASE_URL = os.getenv("GAUSSO_BASE_URL", "http://localhost:11434/v1")
GAUSSO_API_KEY = os.getenv("GAUSSO_API_KEY", "not-needed")
GAUSSO_MODEL = os.getenv("GAUSSO_MODEL", "gausso")

# RAG injection settings
RAG_ENABLED = True
RAG_SYSTEM_PREFIX = """You are a helpful assistant with access to team-specific technical documentation.
Use the provided context to answer questions accurately. If the context doesn't contain relevant information, 
acknowledge this and provide your best general knowledge response."""

