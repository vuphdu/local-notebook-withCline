"""
Vector Store - ChromaDB wrapper for document storage and retrieval
"""
from typing import List, Dict, Optional
from pathlib import Path
import chromadb
from chromadb.config import Settings


class VectorStore:
    """ChromaDB-based vector store for document chunks."""
    
    def __init__(
        self,
        persist_directory: str = "./data/vectordb",
        collection_name: str = "technical_docs"
    ):
        """
        Initialize the vector store.
        
        Args:
            persist_directory: Directory to persist the database
            collection_name: Name of the collection to use
        """
        self.persist_directory = Path(persist_directory)
        self.persist_directory.mkdir(parents=True, exist_ok=True)
        
        self.collection_name = collection_name
        
        # Initialize ChromaDB with persistence
        self.client = chromadb.PersistentClient(
            path=str(self.persist_directory),
            settings=Settings(anonymized_telemetry=False)
        )
        
        self._collection = None
    
    @property
    def collection(self):
        """Get or create the collection."""
        if self._collection is None:
            self._collection = self.client.get_or_create_collection(
                name=self.collection_name,
                metadata={"hnsw:space": "cosine"}  # Use cosine similarity
            )
        return self._collection
    
    def add_chunks(self, chunks: List[Dict]) -> int:
        """
        Add chunks with embeddings to the vector store.
        
        Args:
            chunks: List of chunk dicts with 'content', 'embedding', 'metadata'
            
        Returns:
            Number of chunks added
        """
        if not chunks:
            return 0
        
        ids = []
        embeddings = []
        documents = []
        metadatas = []
        
        for i, chunk in enumerate(chunks):
            chunk_id = chunk.get('metadata', {}).get('chunk_id', f"chunk_{i}")
            ids.append(chunk_id)
            embeddings.append(chunk['embedding'])
            documents.append(chunk['content'])
            
            # Prepare metadata (ChromaDB only supports str, int, float, bool)
            meta = {
                'source': str(chunk.get('source', '')),
                'filename': str(chunk.get('filename', '')),
                'chunk_index': int(chunk.get('chunk_index', 0)),
            }
            metadatas.append(meta)
        
        # Add to collection
        self.collection.add(
            ids=ids,
            embeddings=embeddings,
            documents=documents,
            metadatas=metadatas
        )
        
        return len(chunks)
    
    def search(
        self,
        query_embedding: List[float],
        top_k: int = 5,
        filter_metadata: Optional[Dict] = None
    ) -> List[Dict]:
        """
        Search for similar chunks.
        
        Args:
            query_embedding: Query vector
            top_k: Number of results to return
            filter_metadata: Optional metadata filter
            
        Returns:
            List of result dictionaries with 'content', 'metadata', 'score'
        """
        results = self.collection.query(
            query_embeddings=[query_embedding],
            n_results=top_k,
            where=filter_metadata,
            include=['documents', 'metadatas', 'distances']
        )
        
        # Format results
        formatted = []
        if results['documents'] and results['documents'][0]:
            for i, doc in enumerate(results['documents'][0]):
                formatted.append({
                    'content': doc,
                    'metadata': results['metadatas'][0][i] if results['metadatas'] else {},
                    'score': 1 - results['distances'][0][i] if results['distances'] else 0,  # Convert distance to similarity
                })
        
        return formatted
    
    def delete_by_source(self, source: str) -> int:
        """
        Delete all chunks from a specific source file.
        
        Args:
            source: Source file path
            
        Returns:
            Number of chunks deleted
        """
        # Get chunks with this source
        results = self.collection.get(
            where={"source": source},
            include=['metadatas']
        )
        
        if results['ids']:
            self.collection.delete(ids=results['ids'])
            return len(results['ids'])
        
        return 0
    
    def clear(self):
        """Clear all documents from the collection."""
        self.client.delete_collection(self.collection_name)
        self._collection = None
    
    def get_stats(self) -> Dict:
        """Get statistics about the vector store."""
        return {
            'collection_name': self.collection_name,
            'total_chunks': self.collection.count(),
            'persist_directory': str(self.persist_directory),
        }
    
    def list_sources(self) -> List[str]:
        """List all unique source files in the store."""
        results = self.collection.get(include=['metadatas'])
        sources = set()
        
        for meta in results.get('metadatas', []):
            if meta and 'source' in meta:
                sources.add(meta['source'])
        
        return list(sources)


if __name__ == "__main__":
    # Test the vector store
    store = VectorStore(persist_directory="./test_db", collection_name="test")
    
    # Add test chunks
    test_chunks = [
        {
            'content': 'Test document 1',
            'embedding': [0.1] * 384,  # Dummy embedding
            'source': 'test.pdf',
            'filename': 'test.pdf',
            'chunk_index': 0,
            'metadata': {'chunk_id': 'test_0'}
        }
    ]
    
    count = store.add_chunks(test_chunks)
    print(f"Added {count} chunks")
    print(f"Stats: {store.get_stats()}")
