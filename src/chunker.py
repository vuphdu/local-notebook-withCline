"""
Text Chunker - Split documents into smaller chunks for embedding
Implements smart chunking that preserves context and code blocks
"""
from typing import List, Dict
import re


class TextChunker:
    """Split text into chunks suitable for embedding and retrieval."""
    
    def __init__(
        self,
        chunk_size: int = 512,
        chunk_overlap: int = 50,
        separators: List[str] = None
    ):
        """
        Initialize the chunker.
        
        Args:
            chunk_size: Target size of each chunk in characters
            chunk_overlap: Number of characters to overlap between chunks
            separators: List of separators to use for splitting (in priority order)
        """
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.separators = separators or ["\n\n", "\n", ". ", " ", ""]
    
    def chunk_document(self, document: Dict) -> List[Dict]:
        """
        Chunk a document into smaller pieces.
        
        Args:
            document: Document dict with 'content', 'source', 'filename', 'metadata'
            
        Returns:
            List of chunk dictionaries
        """
        content = document['content']
        chunks = self._split_text(content)
        
        result = []
        for i, chunk_text in enumerate(chunks):
            result.append({
                'content': chunk_text,
                'source': document['source'],
                'filename': document['filename'],
                'chunk_index': i,
                'total_chunks': len(chunks),
                'metadata': {
                    **document.get('metadata', {}),
                    'chunk_id': f"{document['filename']}_{i}",
                }
            })
        
        return result
    
    def chunk_documents(self, documents: List[Dict]) -> List[Dict]:
        """Chunk multiple documents."""
        all_chunks = []
        for doc in documents:
            chunks = self.chunk_document(doc)
            all_chunks.extend(chunks)
        return all_chunks
    
    def _split_text(self, text: str) -> List[str]:
        """
        Split text into chunks using recursive character splitting.
        Preserves code blocks and respects natural boundaries.
        """
        # Preserve code blocks by marking them
        code_blocks = []
        code_pattern = r'```[\s\S]*?```'
        
        def preserve_code(match):
            code_blocks.append(match.group())
            return f"__CODE_BLOCK_{len(code_blocks) - 1}__"
        
        text_with_placeholders = re.sub(code_pattern, preserve_code, text)
        
        # Split the text
        chunks = self._recursive_split(text_with_placeholders, self.separators)
        
        # Restore code blocks
        restored_chunks = []
        for chunk in chunks:
            for i, code_block in enumerate(code_blocks):
                chunk = chunk.replace(f"__CODE_BLOCK_{i}__", code_block)
            restored_chunks.append(chunk)
        
        # Merge small chunks and apply overlap
        final_chunks = self._merge_and_overlap(restored_chunks)
        
        return final_chunks
    
    def _recursive_split(self, text: str, separators: List[str]) -> List[str]:
        """Recursively split text using separators."""
        if not separators:
            return [text] if text.strip() else []
        
        separator = separators[0]
        remaining_separators = separators[1:]
        
        if separator == "":
            # Character-level split as last resort
            return [text[i:i + self.chunk_size] 
                    for i in range(0, len(text), self.chunk_size)]
        
        splits = text.split(separator)
        chunks = []
        current_chunk = ""
        
        for split in splits:
            if not split.strip():
                continue
                
            test_chunk = current_chunk + separator + split if current_chunk else split
            
            if len(test_chunk) <= self.chunk_size:
                current_chunk = test_chunk
            else:
                if current_chunk:
                    chunks.append(current_chunk)
                
                if len(split) > self.chunk_size:
                    # Recursively split with next separator
                    sub_chunks = self._recursive_split(split, remaining_separators)
                    chunks.extend(sub_chunks)
                    current_chunk = ""
                else:
                    current_chunk = split
        
        if current_chunk:
            chunks.append(current_chunk)
        
        return chunks
    
    def _merge_and_overlap(self, chunks: List[str]) -> List[str]:
        """Merge small chunks and add overlap between chunks."""
        if not chunks:
            return []
        
        # Merge very small chunks
        merged = []
        current = ""
        
        for chunk in chunks:
            if len(current) + len(chunk) <= self.chunk_size:
                current = current + "\n" + chunk if current else chunk
            else:
                if current:
                    merged.append(current.strip())
                current = chunk
        
        if current:
            merged.append(current.strip())
        
        # Add overlap
        if self.chunk_overlap <= 0 or len(merged) <= 1:
            return merged
        
        overlapped = []
        for i, chunk in enumerate(merged):
            if i == 0:
                overlapped.append(chunk)
            else:
                # Add overlap from previous chunk
                prev_chunk = merged[i - 1]
                overlap_text = prev_chunk[-self.chunk_overlap:] if len(prev_chunk) > self.chunk_overlap else prev_chunk
                overlapped.append(f"...{overlap_text}\n\n{chunk}")
        
        return overlapped


if __name__ == "__main__":
    # Test the chunker
    chunker = TextChunker(chunk_size=500, chunk_overlap=50)
    
    test_text = """
# Sample Document

This is a test document with multiple sections.

## Section 1

Some content here that explains things.

```python
def hello():
    print("Hello World")
```

## Section 2

More content with Vietnamese: Đây là nội dung tiếng Việt.
"""
    
    test_doc = {'content': test_text, 'source': 'test.md', 'filename': 'test.md', 'metadata': {}}
    chunks = chunker.chunk_document(test_doc)
    
    for chunk in chunks:
        print(f"Chunk {chunk['chunk_index']}: {len(chunk['content'])} chars")
        print(chunk['content'][:100] + "...")
        print("---")
