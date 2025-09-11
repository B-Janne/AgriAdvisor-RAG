# Custom Semantic QA System for Agriculture

AgriAdvisor-RAG is a domain-specific Retrieval-Augmented Generation (RAG) framework built with SQLite + sqlite-vec. It enables efficient semantic search and precise response generation over agricultural Q&A datasets.


## ⚙️ Features

- **Custom Data Pipeline:** prepares agricultural Q&A datasets, generates embeddings, and stores them in SQLite.
- **Hybrid Retrieval Engine:** combines vector similarity search (sqlite-vec) with keyword-based search (FTS5).
- **Response Generation:** integrates Gemini API with prompt engineering to deliver domain-specific answers.
- **Lightweight & Portable:** powered by SQLite, easy to run locally without heavy infrastructure.


## 🚀 Setup

1. Clone the repository

```
git clone https://github.com/B-Janne/AgriAdvisor-RAG.git
cd AgriAdvisor-RAG
```

2. Install dependencies

```
pip install -r requirements.txt
```

3. Configure Environment

Insert your API key into the .env file:
```
GEMINI_API_KEY=your_key_here
```

4. Prepare dataset and insert embeddings
   
Run the ingestion script to prepare the dataset, generate embeddings, and insert them into SQLite:
```
python data_ingestion.py
```

5. Test Retrieval Only
```
python rag_retrieval_engine.py
```
This will allow you to query the system and view retrieved knowledge base entries.

6. Run Full RAG System with Response Generation

```
python rag_response_generator.py
```
This script runs the full pipeline: retrieve relevant Q&A pairs and generate an AI-based answer with Gemini.

## 🔧 Why These Technologies?

- SQLite + sqlite-vec → lightweight, portable, and efficient for semantic search, making the system suitable for local or mobile environments without heavy infrastructure.
- FTS5 (Full-Text Search) → complements vector search with keyword matching, improving retrieval accuracy.
- Gemini API → selected as the LLM backend because its accessible free tier makes it practical for prototyping and experimentation without additional infrastructure costs.

## 📌 Future Improvements

- Add offline embedding models (for full offline mode).
- Expand dataset coverage to more agricultural domains.
- Add evaluation metrics for QA performance.
- Mobile interface for interactive use.

