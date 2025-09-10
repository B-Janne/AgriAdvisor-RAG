"""
Agriculture RAG Data Ingestion Pipeline
"""

import sqlite3
import sqlite_vec 
from typing import List, Dict
import numpy as np
import os

# Required libraries (install with pip)
try:
    from datasets import load_dataset
    from sentence_transformers import SentenceTransformer
    from tqdm import tqdm
except ImportError as e:
    print(f"Missing required library: {e}")
    print("Install with: pip install datasets sentence-transformers tqdm")
    exit(1)

class AgricultureRAGIngestion:
    def __init__(self, db_path: str = "agriculture_rag.db", model_name: str = "all-MiniLM-L6-v2"):
        """
        Initialize the data ingestion pipeline
        
        Args:
            db_path: Path to SQLite database
            model_name: Sentence transformer model for embeddings
        """
        self.db_path = db_path
        self.model_name = model_name
        self.embedding_model = None
        self.conn = None
        
    def setup_database(self):
        """Initialize database connection and create tables if needed"""
        self.conn = sqlite3.connect(self.db_path)
        
        # Enable sqlite-vec extension (assuming it's available)
        try:
             # Find sqlite-vec extension path inside site-packages
            ext_path = os.path.join(sqlite_vec.__path__[0], "vec0.dll")  # Adjust path as needed
            self.conn.enable_load_extension(True)
            self.conn.load_extension(ext_path)
        except Exception as e:
            print(f"Warning: Could not load sqlite-vec extension: {e}")
            print("Vector search will not be available")
        
        # Execute our schema
        with open('schema.sql', 'r') as f:
            schema = f.read()
            self.conn.executescript(schema)
        
        self.conn.commit()
        print("Database initialized successfully")
    
    def load_embedding_model(self):
        """Load sentence transformer model for generating embeddings"""
        print(f"Loading embedding model: {self.model_name}")
        self.embedding_model = SentenceTransformer(self.model_name)
        print(f"Model loaded. Embedding dimension: {self.embedding_model.get_sentence_embedding_dimension()}")
    
    def load_dataset(self) -> List[Dict]:
        """
        Load KisanVaani dataset from Hugging Face
        
        Returns:
            List of Q&A pairs
        """
        print("Loading KisanVaani dataset from Hugging Face...")
        
        try:
            dataset = load_dataset("KisanVaani/agriculture-qa-english-only")
            
            # Extract train split (adjust if different)
            data = dataset['train'] if 'train' in dataset else list(dataset.values())[0]
            
            qa_pairs = []
            for item in tqdm(data, desc="Processing dataset"):
                # Adjust field names based on actual dataset structure
                question = item.get('question', item.get('input', ''))
                answer = item.get('answers', item.get('output', item.get('response', '')))
                
                if question and answer:
                    qa_pairs.append({
                        'question': self.clean_text(question),
                        'answer': self.clean_text(answer)
                    })
            
            print(f"Loaded {len(qa_pairs)} Q&A pairs")
            return qa_pairs
            
        except Exception as e:
            print(f"Error loading dataset: {e}")
            return []
    
    def clean_text(self, text: str) -> str:
        """Clean and normalize text"""
        if not text:
            return ""
        
        # Basic text cleaning
        text = text.strip()
        text = ' '.join(text.split())  # Normalize whitespace
        
        return text
    
    def generate_embeddings(self, texts: List[str], batch_size: int = 32) -> np.ndarray:
        """
        Generate embeddings for a list of texts
        
        Args:
            texts: List of text strings
            batch_size: Batch size for processing
            
        Returns:
            Numpy array of embeddings
        """
        if not self.embedding_model:
            self.load_embedding_model()
        
        print(f"Generating embeddings for {len(texts)} texts...")
        
        embeddings = []
        for i in tqdm(range(0, len(texts), batch_size), desc="Generating embeddings"):
            batch = texts[i:i + batch_size]
            batch_embeddings = self.embedding_model.encode(batch, convert_to_numpy=True)
            embeddings.extend(batch_embeddings)
        
        return np.array(embeddings)
    
    def insert_knowledge_base(self, qa_pairs: List[Dict]):
        """
        Insert Q&A pairs into knowledge_base table
        
        Args:
            qa_pairs: List of unique question-answer dictionaries
        """
        print("Inserting unique Q&A pairs into knowledge_base...")
        
        cursor = self.conn.cursor()
        
        # Double-check for database-level duplicates (in case of re-runs)
        for qa in tqdm(qa_pairs, desc="Inserting Q&A pairs"):
            try:
                cursor.execute("""
                    INSERT INTO knowledge_base (question, answer)
                    VALUES (?, ?)
                """, (qa['question'], qa['answer']))
            except sqlite3.IntegrityError:
                # Skip if somehow a duplicate exists
                print(f"Skipping duplicate entry: {qa['question'][:50]}...")
                continue
        
        self.conn.commit()
        
        # Get actual inserted count
        cursor.execute("SELECT COUNT(*) FROM knowledge_base")
        actual_count = cursor.fetchone()[0]
        print(f"Successfully inserted {actual_count} Q&A pairs into knowledge_base")
    
    def insert_embeddings(self, embeddings: np.ndarray):
        """
        Insert embeddings into knowledge_vectors table
        
        Args:
            embeddings: Numpy array of embeddings
        """
        print("Inserting embeddings into knowledge_vectors...")
        
        cursor = self.conn.cursor()
        
        # Get knowledge_base IDs
        cursor.execute("SELECT id FROM knowledge_base ORDER BY id")
        kb_ids = [row[0] for row in cursor.fetchall()]
        
        if len(kb_ids) != len(embeddings):
            raise ValueError(f"Mismatch: {len(kb_ids)} KB entries vs {len(embeddings)} embeddings")
        
        try:
            for kb_id, embedding in tqdm(zip(kb_ids, embeddings), desc="Inserting embeddings"):
                # Convert embedding to format expected by sqlite-vec
                embedding_blob = embedding.tobytes()
                cursor.execute("""
                    INSERT INTO knowledge_vectors (id, embedding)
                    VALUES (?, ?)
                """, (kb_id, embedding_blob))
            
            self.conn.commit()
            print(f"Inserted {len(embeddings)} embeddings into knowledge_vectors")
            
        except Exception as e:
            print(f"Error inserting embeddings: {e}")
            print("This might be due to sqlite-vec not being available")
    
    def update_sync_status(self, record_count: int):
        """Update sync status table"""
        cursor = self.conn.cursor()
        cursor.execute("""
            UPDATE sync_status 
            SET last_sync_at = CURRENT_TIMESTAMP, record_count = ?
            WHERE table_name = 'knowledge_base'
        """, (record_count,))
        self.conn.commit()
    
    def verify_data(self):
        """Verify that data was inserted correctly"""
        cursor = self.conn.cursor()
        
        # Check knowledge_base count
        cursor.execute("SELECT COUNT(*) FROM knowledge_base")
        kb_count = cursor.fetchone()[0]
        
        # Check FTS count
        cursor.execute("SELECT COUNT(*) FROM knowledge_fts")
        fts_count = cursor.fetchone()[0]
        
        print(f"\nData verification:")
        print(f"Knowledge base entries: {kb_count}")
        print(f"FTS entries: {fts_count}")
        
        # Check vectors if available
        try:
            cursor.execute("SELECT COUNT(*) FROM knowledge_vectors")
            vec_count = cursor.fetchone()[0]
            print(f"Vector entries: {vec_count}")
        except:
            print("Vector entries: Not available (sqlite-vec not loaded)")
        
        # Show sample data
        cursor.execute("SELECT question, answer FROM knowledge_base LIMIT 3")
        samples = cursor.fetchall()
        
        print(f"\nSample entries:")
        for i, (q, a) in enumerate(samples, 1):
            print(f"{i}. Q: {q[:100]}...")
            print(f"   A: {a[:100]}...")
    
    def run_ingestion(self):
        """Run the complete data ingestion pipeline"""
        print("Starting Agriculture RAG Data Ingestion Pipeline")
        print("=" * 50)
        
        try:
            # Step 1: Setup database
            self.setup_database()
            
            # Step 2: Load dataset
            qa_pairs = self.load_dataset()
            if not qa_pairs:
                print("No data loaded. Exiting.")
                return
            
            # Step 3: Insert Q&A pairs
            self.insert_knowledge_base(qa_pairs)
            
            # Step 4: Generate and insert embeddings
            try:
                self.load_embedding_model()
                
                # Combine question and answer for embedding
                # texts = [f"{qa['question']} {qa['answer']}" for qa in qa_pairs]
                # Use question for embedding
                texts = [f"{qa['question']}" for qa in qa_pairs]

                embeddings = self.generate_embeddings(texts)
                self.insert_embeddings(embeddings)
                
            except Exception as e:
                print(f"Error with embeddings: {e}")
                print("Continuing without embeddings...")
            
            # Step 5: Update sync status
            self.update_sync_status(len(qa_pairs))
            
            # Step 6: Verify data
            self.verify_data()
            
            print(f"\n✅ Data ingestion completed successfully!")
            print(f"Database saved to: {self.db_path}")
            
        except Exception as e:
            print(f"❌ Error during ingestion: {e}")
            raise
        
        finally:
            if self.conn:
                self.conn.close()

def main():
    """Main function to run the ingestion pipeline"""
    
    # Configuration
    DB_PATH = "agriculture_rag.db"
    MODEL_NAME = "all-MiniLM-L6-v2"  # Small, fast model
    
    # Alternative models:
    # MODEL_NAME = "all-mpnet-base-v2"  # Better quality, slower
    # MODEL_NAME = "paraphrase-MiniLM-L3-v2"  # Even smaller
    
    ingestion = AgricultureRAGIngestion(
        db_path=DB_PATH,
        model_name=MODEL_NAME
    )
    
    ingestion.run_ingestion()

if __name__ == "__main__":
    main()