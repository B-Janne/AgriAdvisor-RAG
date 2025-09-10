"""
Agriculture RAG Retrieval Engine
Handles query processing and retrieval from SQLite database
"""

import sqlite3
import sqlite_vec 
import numpy as np
from typing import List, Dict, Tuple, Optional
from dataclasses import dataclass
import os
import re
import time

try:
    from sentence_transformers import SentenceTransformer
except ImportError:
    print("Install sentence-transformers: pip install sentence-transformers")

@dataclass
class RetrievalResult:
    """Data class for retrieval results"""
    id: int
    question: str
    answer: str
    score: float
    method: str  # 'vector', 'fts', 'hybrid'
    
class AgricultureRAGRetriever:
    def __init__(self, db_path: str = "agriculture_rag.db", model_name: str = "all-MiniLM-L6-v2"):
        """
        Initialize the RAG retrieval engine
        
        Args:
            db_path: Path to SQLite database
            model_name: Sentence transformer model for embeddings
        """
        self.db_path = db_path
        self.model_name = model_name
        self.embedding_model = None
        self.conn = None
        
        self._setup_database()
        self._load_embedding_model()
    
    def _setup_database(self):
        """Initialize database connection"""
        self.conn = sqlite3.connect(self.db_path)
        
        # Enable sqlite-vec if available
        try:
            ext_path = os.path.join(sqlite_vec.__path__[0], "vec0.dll")
            self.conn.enable_load_extension(True)
            self.conn.load_extension(ext_path)
            self.vector_search_available = True
            print("✅ Vector search enabled")
        except Exception as e:
            print(f"⚠️ Vector search not available: {e}")
            self.vector_search_available = False
    
    def _load_embedding_model(self):
        """Load sentence transformer model"""
        try:
            print(f"Loading embedding model: {self.model_name}")
            self.embedding_model = SentenceTransformer(self.model_name)
            print("✅ Embedding model loaded")
        except Exception as e:
            print(f"❌ Failed to load embedding model: {e}")
            self.embedding_model = None
    
    def _clean_query(self, query: str) -> str:
        """Clean and normalize user query"""
        if not query:
            return ""
        
        # Basic cleaning
        query = query.strip()
        query = ' '.join(query.split())  # Normalize whitespace
        
        return query
    
    def vector_search(self, query: str, top_k: int = 5) -> List[RetrievalResult]:
        """
        Perform vector similarity search
        
        Args:
            query: User query string
            top_k: Number of results to return
            
        Returns:
            List of RetrievalResult objects
        """
        if not self.vector_search_available or not self.embedding_model:
            print("Vector search not available")
            return []
        
        try:
            # Generate query embedding
            query_embedding = self.embedding_model.encode([query], convert_to_numpy=True)[0]
            
            # Convert to bytes for SQLite
            query_blob = query_embedding.tobytes()
            
            cursor = self.conn.cursor()
            
            # Vector similarity search using sqlite-vec
            cursor.execute("""
                SELECT kb.id, kb.question, kb.answer, 
                       vec_distance_cosine(kv.embedding, ?) as distance
                FROM knowledge_base kb
                JOIN knowledge_vectors kv ON kb.id = kv.id
                ORDER BY distance ASC
                LIMIT ?
            """, (query_blob, top_k))
            
            results = []
            for row in cursor.fetchall():
                kb_id, question, answer, distance = row
                # Convert distance to similarity score (1 - cosine_distance)
                similarity = 1.0 - distance
                
                results.append(RetrievalResult(
                    id=kb_id,
                    question=question,
                    answer=answer,
                    score=similarity,
                    method='vector'
                ))
            
            return results
            
        except Exception as e:
            print(f"Error in vector search: {e}")
            return []
    
    def keyword_search(self, query: str, top_k: int = 5) -> List[RetrievalResult]:
        """
        Perform full-text search using FTS5
        
        Args:
            query: User query string
            top_k: Number of results to return
            
        Returns:
            List of RetrievalResult objects
        """
        try:
            # Prepare FTS query - escape special characters
            fts_query = self._prepare_fts_query(query)
            
            cursor = self.conn.cursor()
            
            # FTS search with ranking
            cursor.execute("""
                SELECT kb.id, kb.question, kb.answer, 
                       bm25(knowledge_fts) as score
                FROM knowledge_fts
                JOIN knowledge_base kb ON knowledge_fts.rowid = kb.id
                WHERE knowledge_fts MATCH ?
                ORDER BY score DESC
                LIMIT ?
            """, (fts_query, top_k))
            
            results = []
            for row in cursor.fetchall():
                kb_id, question, answer, score = row
                
                results.append(RetrievalResult(
                    id=kb_id,
                    question=question,
                    answer=answer,
                    score=score,
                    method='fts'
                ))
            
            return results
            
        except Exception as e:
            print(f"Error in keyword search: {e}")
            return []
    
    def _prepare_fts_query(self, query: str) -> str:
        """Prepare query for FTS5 search"""
        # Remove special FTS characters and split into terms
        terms = re.findall(r'\b\w+\b', query.lower())
        
        if not terms:
            return query
        
        # Create FTS query - use OR for broader matching
        fts_query = ' OR '.join(f'"{term}"' for term in terms)
        
        return fts_query
    
    def hybrid_search(self, query: str, top_k: int = 5, 
                     vector_weight: float = 0.7, keyword_weight: float = 0.3,
                     min_score: float = 0.1) -> List[RetrievalResult]:
        """
        Perform hybrid search combining vector and keyword search
        
        Args:
            query: User query string
            top_k: Number of results to return
            vector_weight: Weight for vector search scores
            keyword_weight: Weight for keyword search scores
            min_score: Minimum score threshold for results
            
        Returns:
            List of RetrievalResult objects
        """
        # Get results from both methods
        vector_results = self.vector_search(query, top_k * 2)  # Get more to have options
        keyword_results = self.keyword_search(query, top_k * 2)
        
        # Combine and re-rank results using question content as unique key
        combined_scores = {}
        
        # Normalize and weight vector scores
        if vector_results:
            max_vector_score = max(r.score for r in vector_results) if vector_results else 1
            for result in vector_results:
                normalized_score = result.score / max_vector_score if max_vector_score > 0 else 0
                
                # Use question as unique key (case-insensitive, stripped)
                question_key = result.question.lower().strip()
                
                combined_scores[question_key] = {
                    'result': result,  # Keep the first occurrence
                    'vector_score': normalized_score * vector_weight,
                    'keyword_score': 0
                }
        
        # Normalize and weight keyword scores
        if keyword_results:
            max_keyword_score = max(r.score for r in keyword_results) if keyword_results else 1
            for result in keyword_results:
                normalized_score = result.score / max_keyword_score if max_keyword_score > 0 else 0
                
                question_key = result.question.lower().strip()
                
                if question_key in combined_scores:
                    # Entry exists from vector search, just add keyword score
                    combined_scores[question_key]['keyword_score'] = normalized_score * keyword_weight
                else:
                    # New entry from keyword search only
                    combined_scores[question_key] = {
                        'result': result,
                        'vector_score': 0,
                        'keyword_score': normalized_score * keyword_weight
                    }
        
        # Calculate final hybrid scores and filter by minimum score
        hybrid_results = []
        for question_key, entry in combined_scores.items():
            final_score = entry['vector_score'] + entry['keyword_score']
            
            # Only include results above minimum score threshold
            if final_score >= min_score:
                result = entry['result']
                hybrid_results.append(RetrievalResult(
                    id=result.id,
                    question=result.question,
                    answer=result.answer,
                    score=final_score,
                    method='hybrid'
                ))
        
        # Sort by final score and return top_k unique results
        hybrid_results.sort(key=lambda x: x.score, reverse=True)
        
        return hybrid_results[:top_k]
    
    def search(self, query: str, method: str = 'hybrid', top_k: int = 5) -> List[RetrievalResult]:
        """
        Main search interface
        
        Args:
            query: User query string
            method: Search method ('vector', 'keyword', 'hybrid')
            top_k: Number of results to return
            
        Returns:
            List of RetrievalResult objects
        """
        query = self._clean_query(query)
        
        if not query:
            return []
        
        start_time = time.time()
        
        if method == 'vector':
            results = self.vector_search(query, top_k)
        elif method == 'keyword':
            results = self.keyword_search(query, top_k)
        elif method == 'hybrid':
            results = self.hybrid_search(query, top_k)
        else:
            raise ValueError(f"Unknown search method: {method}")
        
        search_time = time.time() - start_time
        print(f"Search completed in {search_time:.3f}s using {method} method")
        
        return results
    
    def get_answer_by_id(self, kb_id: int) -> Optional[Dict]:
        """Get specific knowledge base entry by ID"""
        cursor = self.conn.cursor()
        cursor.execute("""
            SELECT id, question, answer FROM knowledge_base WHERE id = ?
        """, (kb_id,))
        
        row = cursor.fetchone()
        if row:
            return {
                'id': row[0],
                'question': row[1],
                'answer': row[2]
            }
        return None
    
    def close(self):
        """Close database connection"""
        if self.conn:
            self.conn.close()

# Example usage and testing
def main():
    """Test the retrieval engine"""
    
    retriever = AgricultureRAGRetriever()
    
    # Test queries
    test_queries = [
        "How to control pest in tomato plants?",
        "How to increase crop yield?",
        "What are the symptoms of plant diseases?"
    ]
    
    print("Testing Agriculture RAG Retrieval Engine")
    print("=" * 50)
    
    for query in test_queries:
        print(f"\n🔍 Query: {query}")
        print("-" * 30)
        
        # Test hybrid search
        results = retriever.search(query, method='hybrid', top_k=3)
        
        for i, result in enumerate(results, 1):
            print(f"{i}. Score: {result.score:.3f} | Method: {result.method}")
            print(f"   Q: {result.question[:100]}...")
            print(f"   A: {result.answer[:150]}...")
            print()
    
    retriever.close()

if __name__ == "__main__":
    main()