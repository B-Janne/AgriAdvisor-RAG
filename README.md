# Custom Semantic QA System for Agriculture

AgriAdvisor-RAG is a domain-specific Retrieval-Augmented Generation (RAG) framework built with SQLite + sqlite-vec. It enables efficient semantic search and precise response generation over agricultural Q&A datasets, with an interactive web interface for asking questions directly.

## ⚙️ Features

- **Custom Data Pipeline:** prepares agricultural Q&A datasets, generates embeddings, and stores them in SQLite.
- **Hybrid Retrieval Engine:** combines vector similarity search (sqlite-vec) with keyword-based search (FTS5).
- **Response Generation:** integrates Gemini API with prompt engineering to deliver domain-specific answers.
- **Interactive Web Interface:** a FastAPI backend and chat-style frontend for asking questions, selecting retrieval methods, and inspecting retrieved sources.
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

5. Run the Web Interface (recommended)

```
uvicorn app:app --reload
```

Open `http://localhost:8000` and ask questions through the chat interface. You can switch between hybrid, vector, and keyword retrieval, and expand each answer to see the retrieved source Q&A pairs. If no `GEMINI_API_KEY` is configured, the interface automatically falls back to retrieval-only mode.

6. Or Test via Command Line

Test retrieval only:
```
python rag_retrieval_engine.py
```
This will allow you to query the system and view retrieved knowledge base entries.

Run the full pipeline (retrieval + Gemini generation):
```
python rag_response_generator.py
```

## 🔧 Why These Technologies?

- SQLite + sqlite-vec → lightweight, portable, and efficient for semantic search, making the system suitable for local or mobile environments without heavy infrastructure.
- FTS5 (Full-Text Search) → complements vector search with keyword matching, improving retrieval accuracy.
- Gemini API → selected as the LLM backend because its accessible free tier makes it practical for prototyping and experimentation without additional infrastructure costs.
- FastAPI → lightweight, async-friendly backend for exposing the RAG system as a REST API without extra infrastructure.

## 📌 Future Improvements

- Add offline embedding models (for full offline mode).
- Expand dataset coverage to more agricultural domains.
- Add evaluation metrics for QA performance.
- Deploy the web interface for public access.
- Mobile-optimized interface.
