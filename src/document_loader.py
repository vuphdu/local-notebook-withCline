"""
Document Loader - Load and extract text from various document formats
Supports: PDF, Markdown, Text, Word documents
"""
import os
from pathlib import Path
from typing import List, Dict, Optional
import fitz  # PyMuPDF
from docx import Document as DocxDocument
import markdown


class DocumentLoader:
    """Load documents from various formats and extract text content."""
    
    SUPPORTED_EXTENSIONS = {'.pdf', '.md', '.txt', '.docx', '.doc'}
    
    def __init__(self):
        self.md_converter = markdown.Markdown()
    
    def load_file(self, file_path: str) -> Dict:
        """
        Load a single file and extract its content.
        
        Args:
            file_path: Path to the document file
            
        Returns:
            Dict with 'content', 'metadata', and 'source' keys
        """
        path = Path(file_path)
        
        if not path.exists():
            raise FileNotFoundError(f"File not found: {file_path}")
        
        extension = path.suffix.lower()
        
        if extension not in self.SUPPORTED_EXTENSIONS:
            raise ValueError(f"Unsupported file format: {extension}")
        
        # Extract content based on file type
        if extension == '.pdf':
            content = self._load_pdf(path)
        elif extension == '.md':
            content = self._load_markdown(path)
        elif extension == '.txt':
            content = self._load_text(path)
        elif extension in ['.docx', '.doc']:
            content = self._load_docx(path)
        else:
            content = self._load_text(path)
        
        return {
            'content': content,
            'source': str(path.absolute()),
            'filename': path.name,
            'metadata': {
                'extension': extension,
                'size_bytes': path.stat().st_size,
            }
        }
    
    def load_directory(self, directory_path: str, recursive: bool = True) -> List[Dict]:
        """
        Load all supported documents from a directory.
        
        Args:
            directory_path: Path to the directory
            recursive: Whether to search subdirectories
            
        Returns:
            List of document dictionaries
        """
        path = Path(directory_path)
        
        if not path.is_dir():
            raise NotADirectoryError(f"Not a directory: {directory_path}")
        
        documents = []
        pattern = '**/*' if recursive else '*'
        
        for file_path in path.glob(pattern):
            if file_path.is_file() and file_path.suffix.lower() in self.SUPPORTED_EXTENSIONS:
                try:
                    doc = self.load_file(str(file_path))
                    documents.append(doc)
                except Exception as e:
                    print(f"Warning: Failed to load {file_path}: {e}")
        
        return documents
    
    def _load_pdf(self, path: Path) -> str:
        """Extract text from PDF file."""
        text_parts = []
        
        with fitz.open(str(path)) as doc:
            for page_num, page in enumerate(doc):
                text = page.get_text()
                if text.strip():
                    text_parts.append(f"[Page {page_num + 1}]\n{text}")
        
        return "\n\n".join(text_parts)
    
    def _load_markdown(self, path: Path) -> str:
        """Load markdown file and return raw content (preserve formatting)."""
        with open(path, 'r', encoding='utf-8') as f:
            return f.read()
    
    def _load_text(self, path: Path) -> str:
        """Load plain text file."""
        # Try multiple encodings
        encodings = ['utf-8', 'utf-16', 'latin-1', 'cp1252']
        
        for encoding in encodings:
            try:
                with open(path, 'r', encoding=encoding) as f:
                    return f.read()
            except UnicodeDecodeError:
                continue
        
        # Fallback with error handling
        with open(path, 'r', encoding='utf-8', errors='ignore') as f:
            return f.read()
    
    def _load_docx(self, path: Path) -> str:
        """Extract text from Word document."""
        doc = DocxDocument(str(path))
        paragraphs = [para.text for para in doc.paragraphs if para.text.strip()]
        return "\n\n".join(paragraphs)


if __name__ == "__main__":
    # Test the loader
    loader = DocumentLoader()
    print(f"Supported formats: {loader.SUPPORTED_EXTENSIONS}")
