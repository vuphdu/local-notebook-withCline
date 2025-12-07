"""
RAG Service - Orchestrates the complete RAG pipeline
"""
from typing import List, Dict, Optional
from pathlib import Path
import pyperclip

from src.document_loader import DocumentLoader
from src.chunker import TextChunker
from src.embedder import EmbeddingService
from src.vector_store import VectorStore
import config


class RAGService:
    """Main RAG service that orchestrates document processing and querying."""
    
    def __init__(
        self,
        embedding_model: str = None,
        persist_directory: str = None,
        collection_name: str = None
    ):
        """
        Initialize the RAG service.
        
        Args:
            embedding_model: HuggingFace model name for embeddings
            persist_directory: Directory for vector DB persistence
            collection_name: Name of the vector DB collection
        """
        self.embedding_model = embedding_model or config.EMBEDDING_MODEL
        self.persist_directory = persist_directory or str(config.VECTOR_DB_DIR)
        self.collection_name = collection_name or config.COLLECTION_NAME
        
        # Initialize components
        self.loader = DocumentLoader()
        self.chunker = TextChunker(
            chunk_size=config.CHUNK_SIZE,
            chunk_overlap=config.CHUNK_OVERLAP,
            separators=config.SEPARATORS
        )
        self.embedder = EmbeddingService(
            model_name=self.embedding_model,
            device=config.EMBEDDING_DEVICE
        )
        self.vector_store = VectorStore(
            persist_directory=self.persist_directory,
            collection_name=self.collection_name
        )
    
    def process_file(self, file_path: str) -> Dict:
        """
        Process a single file and add to vector store.
        
        Args:
            file_path: Path to the document file
            
        Returns:
            Processing result with stats
        """
        # Load document
        document = self.loader.load_file(file_path)
        
        # Chunk document
        chunks = self.chunker.chunk_document(document)
        
        # Generate embeddings
        chunks_with_embeddings = self.embedder.embed_chunks(chunks)
        
        # Store in vector DB
        count = self.vector_store.add_chunks(chunks_with_embeddings)
        
        return {
            'status': 'success',
            'file': file_path,
            'chunks_created': count,
            'document_size': len(document['content']),
        }
    
    def process_directory(self, directory_path: str, recursive: bool = True) -> Dict:
        """
        Process all documents in a directory.
        
        Args:
            directory_path: Path to directory containing documents
            recursive: Whether to search subdirectories
            
        Returns:
            Processing result with stats
        """
        documents = self.loader.load_directory(directory_path, recursive)
        
        if not documents:
            return {
                'status': 'warning',
                'message': 'No supported documents found',
                'files_processed': 0,
            }
        
        all_chunks = self.chunker.chunk_documents(documents)
        chunks_with_embeddings = self.embedder.embed_chunks(all_chunks)
        count = self.vector_store.add_chunks(chunks_with_embeddings)
        
        return {
            'status': 'success',
            'files_processed': len(documents),
            'total_chunks': count,
        }
    
    def query(
        self,
        question: str,
        top_k: int = None,
        format_for_cline: bool = True
    ) -> Dict:
        """
        Query the knowledge base.
        
        Args:
            question: User's question
            top_k: Number of results to retrieve
            format_for_cline: Whether to format output for Cline context injection
            
        Returns:
            Query result with context and formatted output
        """
        top_k = top_k or config.TOP_K_RESULTS
        
        # Embed the query
        query_embedding = self.embedder.embed_text(question)
        
        # Search vector store
        results = self.vector_store.search(query_embedding, top_k=top_k)
        
        if not results:
            return {
                'status': 'no_results',
                'message': 'No relevant documents found',
                'context': '',
                'formatted_prompt': question,
            }
        
        # Build context from results
        context_parts = []
        for i, result in enumerate(results):
            source = result['metadata'].get('filename', 'Unknown')
            score = result.get('score', 0)
            content = result['content']
            context_parts.append(
                f"[Source {i+1}: {source} (relevance: {score:.2f})]\n{content}"
            )
        
        context = "\n\n---\n\n".join(context_parts)
        
        # Format for Cline
        if format_for_cline:
            formatted_prompt = config.CONTEXT_TEMPLATE.format(
                context=context,
                query=question
            )
        else:
            formatted_prompt = f"Context:\n{context}\n\nQuestion: {question}"
        
        return {
            'status': 'success',
            'question': question,
            'results_count': len(results),
            'context': context,
            'formatted_prompt': formatted_prompt,
            'sources': [r['metadata'].get('filename', 'Unknown') for r in results],
        }
    
    def query_and_copy(self, question: str, top_k: int = None) -> Dict:
        """
        Query and automatically copy the formatted prompt to clipboard.
        
        Args:
            question: User's question
            top_k: Number of results to retrieve
            
        Returns:
            Query result with clipboard status
        """
        result = self.query(question, top_k=top_k, format_for_cline=True)
        
        if result['status'] == 'success':
            try:
                pyperclip.copy(result['formatted_prompt'])
                result['clipboard'] = 'copied'
            except Exception as e:
                result['clipboard'] = f'failed: {str(e)}'
        
        return result
    
    def get_stats(self) -> Dict:
        """Get statistics about the knowledge base."""
        store_stats = self.vector_store.get_stats()
        sources = self.vector_store.list_sources()
        
        return {
            **store_stats,
            'sources': sources,
            'embedding_model': self.embedding_model,
        }
    
    def delete_source(self, source: str) -> Dict:
        """Delete all chunks from a specific source file."""
        count = self.vector_store.delete_by_source(source)
        return {
            'status': 'success',
            'source': source,
            'chunks_deleted': count,
        }
    
    def clear_all(self) -> Dict:
        """Clear all documents from the knowledge base."""
        self.vector_store.clear()
        return {
            'status': 'success',
            'message': 'All documents cleared',
        }


if __name__ == "__main__":
    # Test the RAG service
    rag = RAGService()
    print(f"RAG Service initialized")
    print(f"Stats: {rag.get_stats()}")
