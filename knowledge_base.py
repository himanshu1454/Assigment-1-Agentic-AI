import os
import PyPDF2
import faiss
import numpy as np
from typing import List, Dict, Tuple
from sentence_transformers import SentenceTransformer
from utils import TextUtils
from config import Config

class KnowledgeBase:
    def __init__(self):
        self.encoder = SentenceTransformer(Config.EMBEDDING_MODEL_NAME)
        self.index = None
        self.chunks = []
        self.metadata = []  # Stores section info, page numbers, etc.

    def load_pdf(self, pdf_path: str):
        """Extracts text from PDF and chunks it."""
        print(f"Loading PDF from {pdf_path}...")
        if not os.path.exists(pdf_path):
            raise FileNotFoundError(f"PDF not found at {pdf_path}")
        
        text_content = []
        with open(pdf_path, 'rb') as f:
            reader = PyPDF2.PdfReader(f)
            for i, page in enumerate(reader.pages):
                text = page.extract_text()
                if text:
                    text_content.append({"page": i + 1, "text": text})
        
        self._chunk_text(text_content)
        self._build_index()
        print(f"PDF loaded. Created {len(self.chunks)} chunks.")

    def _chunk_text(self, pages: List[Dict]):
        """Splits text into overlapping chunks."""
        self.chunks = []
        self.metadata = []
        
        for page in pages:
            text = TextUtils.clean_text(page["text"])
            page_num = page["page"]
            
            # Simple sliding window chunking
            start = 0
            while start < len(text):
                end = min(start + Config.CHUNK_SIZE, len(text))
                chunk = text[start:end]
                
                # Check for section based on the chunk content
                section = TextUtils.detect_section(chunk)
                
                self.chunks.append(chunk)
                self.metadata.append({
                    "page": page_num,
                    "section": section,
                    "entities": TextUtils.extract_entities(chunk)
                })
                
                start += (Config.CHUNK_SIZE - Config.CHUNK_OVERLAP)

    def _build_index(self):
        """Encodes chunks and builds FAISS index."""
        print("Generating embeddings...")
        embeddings = self.encoder.encode(self.chunks, convert_to_numpy=True)
        dimension = embeddings.shape[1]
        
        self.index = faiss.IndexFlatL2(dimension)
        self.index.add(embeddings)
        print("FAISS index built.")

    def search(self, query: str, k: int = Config.TOP_K_RETRIEVAL) -> List[Dict]:
        """Searches for relevant chunks."""
        # Expand query for better retrieval
        expanded_query = TextUtils.expand_query(query)
        
        query_vector = self.encoder.encode([expanded_query], convert_to_numpy=True)
        distances, indices = self.index.search(query_vector, k)
        
        results = []
        for i in range(k):
            idx = indices[0][i]
            dist = distances[0][i]
            if idx < len(self.chunks):
                results.append({
                    "text": self.chunks[idx],
                    "metadata": self.metadata[idx],
                    "score": float(1 / (1 + dist))  # Convert L2 distance to similarity score
                })
        return results
