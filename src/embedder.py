"""
Embedding Service - Generate embeddings using CPU-optimized model
Uses sentence-transformers with multilingual support
"""
from typing import List, Union
from sentence_transformers import SentenceTransformer
import numpy as np
from tqdm import tqdm


class EmbeddingService:
    """Generate embeddings for text using a local CPU-optimized model."""
    
    def __init__(
        self,
        model_name: str = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
        device: str = "cpu"
    ):
        """
        Initialize the embedding service.
        
        Args:
            model_name: HuggingFace model name for embeddings
            device: Device to run inference on ('cpu' or 'cuda')
        """
        self.model_name = model_name
        self.device = device
        self._model = None
    
    @property
    def model(self) -> SentenceTransformer:
        """Lazy load the model."""
        if self._model is None:
            print(f"Loading embedding model: {self.model_name}...")
            self._model = SentenceTransformer(self.model_name, device=self.device)
            print(f"Model loaded successfully on {self.device}")
        return self._model
    
    def embed_text(self, text: str) -> List[float]:
        """
        Embed a single text string.
        
        Args:
            text: Text to embed
            
        Returns:
            List of floats representing the embedding vector
        """
        embedding = self.model.encode(text, convert_to_numpy=True)
        return embedding.tolist()
    
    def embed_texts(
        self,
        texts: List[str],
        batch_size: int = 32,
        show_progress: bool = True
    ) -> List[List[float]]:
        """
        Embed multiple texts with batching.
        
        Args:
            texts: List of texts to embed
            batch_size: Number of texts to process at once
            show_progress: Whether to show progress bar
            
        Returns:
            List of embedding vectors
        """
        if not texts:
            return []
        
        embeddings = self.model.encode(
            texts,
            batch_size=batch_size,
            show_progress_bar=show_progress,
            convert_to_numpy=True
        )
        
        return embeddings.tolist()
    
    def embed_chunks(
        self,
        chunks: List[dict],
        content_key: str = 'content',
        batch_size: int = 32
    ) -> List[dict]:
        """
        Embed chunks and add embedding to each chunk dict.
        
        Args:
            chunks: List of chunk dictionaries
            content_key: Key in dict containing text content
            batch_size: Batch size for embedding
            
        Returns:
            Chunks with 'embedding' key added
        """
        texts = [chunk[content_key] for chunk in chunks]
        embeddings = self.embed_texts(texts, batch_size=batch_size)
        
        for chunk, embedding in zip(chunks, embeddings):
            chunk['embedding'] = embedding
        
        return chunks
    
    def get_embedding_dimension(self) -> int:
        """Get the dimension of the embedding vectors."""
        return self.model.get_sentence_embedding_dimension()


if __name__ == "__main__":
    # Test the embedding service
    service = EmbeddingService()
    
    # Test single embedding
    text = "Đây là một ví dụ về tiếng Việt. This is an example in English."
    embedding = service.embed_text(text)
    print(f"Embedding dimension: {len(embedding)}")
    
    # Test batch embedding
    texts = [
        "First document about Python programming",
        "Tài liệu về kiến trúc phần mềm",
        "API documentation for REST services"
    ]
    embeddings = service.embed_texts(texts, show_progress=False)
    print(f"Embedded {len(embeddings)} texts")
