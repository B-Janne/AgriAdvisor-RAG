"""
Agriculture RAG Response Generator
Combines retrieval results with Gemini API for final answer generation
"""

import json
import time
from typing import List, Dict, Optional
from dataclasses import dataclass
import requests
from dotenv import load_dotenv
import os

# Import our retrieval engine
from rag_retrieval_engine import AgricultureRAGRetriever, RetrievalResult

@dataclass
class RAGResponse:
    """Data class for RAG system response"""
    answer: str
    sources: List[Dict]
    query: str
    retrieval_method: str
    response_time: float
    model_used: str

class AgricultureRAGGenerator:
    def __init__(self, 
                 db_path: str = "agriculture_rag.db",
                 gemini_api_key: str = None,
                 model_name: str = "gemini-1.5-flash"):
        """
        Initialize RAG response generator
        
        Args:
            db_path: Path to SQLite database
            gemini_api_key: Google Gemini API key
            model_name: Gemini model to use
        """
        self.db_path = db_path
        self.gemini_api_key = gemini_api_key
        self.model_name = model_name
        self.gemini_url = f"https://generativelanguage.googleapis.com/v1beta/models/{model_name}:generateContent"
        
        # Initialize retriever
        self.retriever = AgricultureRAGRetriever(db_path)
        
        if not gemini_api_key:
            print("⚠️ No Gemini API key provided. Set GEMINI_API_KEY environment variable.")
            print("Get your free API key from: https://makersuite.google.com/app/apikey")
    
    def _call_gemini(self, prompt: str, max_retries: int = 3) -> Optional[str]:
        """
        Call Gemini API with retry logic
        
        Args:
            prompt: Input prompt for the model
            max_retries: Number of retry attempts
            
        Returns:
            Generated response text or None if failed
        """
        if not self.gemini_api_key:
            return None
        
        headers = {
            'Content-Type': 'application/json',
        }
        
        payload = {
            "contents": [{
                "parts": [{
                    "text": prompt
                }]
            }],
            "generationConfig": {
                "temperature": 0.3,  # Lower temperature for more factual responses
                "topK": 40,
                "topP": 0.8,
                "maxOutputTokens": 1024,
                "stopSequences": []
            },
            "safetySettings": [
                {"category": "HARM_CATEGORY_HARASSMENT", "threshold": "BLOCK_MEDIUM_AND_ABOVE"},
                {"category": "HARM_CATEGORY_HATE_SPEECH", "threshold": "BLOCK_MEDIUM_AND_ABOVE"},
                {"category": "HARM_CATEGORY_SEXUALLY_EXPLICIT", "threshold": "BLOCK_MEDIUM_AND_ABOVE"},
                {"category": "HARM_CATEGORY_DANGEROUS_CONTENT", "threshold": "BLOCK_MEDIUM_AND_ABOVE"}
            ]
        }
        
        for attempt in range(max_retries):
            try:
                response = requests.post(
                    f"{self.gemini_url}?key={self.gemini_api_key}",
                    headers=headers,
                    json=payload,
                    timeout=30
                )
                
                if response.status_code == 200:
                    result = response.json()
                    if 'candidates' in result and len(result['candidates']) > 0:
                        content = result['candidates'][0]['content']['parts'][0]['text']
                        return content.strip()
                    else:
                        print(f"No candidates in response: {result}")
                        return None
                
                elif response.status_code == 429:  # Rate limit
                    wait_time = 2 ** attempt  # Exponential backoff
                    print(f"Rate limited. Waiting {wait_time}s before retry {attempt + 1}/{max_retries}")
                    time.sleep(wait_time)
                    continue
                
                else:
                    print(f"API error {response.status_code}: {response.text}")
                    return None
                    
            except Exception as e:
                print(f"Error calling Gemini API (attempt {attempt + 1}): {e}")
                if attempt < max_retries - 1:
                    time.sleep(1)
                    continue
                return None
        
        return None
    
    def _create_rag_prompt(self, query: str, contexts: List[RetrievalResult]) -> str:
        """
        Create RAG prompt combining query and retrieved contexts
        
        Args:
            query: User's question
            contexts: Retrieved relevant contexts
            
        Returns:
            Formatted prompt for the LLM
        """
        if not contexts:
            return f"""
You are an expert agricultural advisor. A farmer has asked you the following question:

Question: {query}

I don't have specific information from my knowledge base to answer this question. Please provide helpful general agricultural advice based on your knowledge, but mention that for specific local conditions, it's best to consult local agricultural extension services.

Please provide a clear, practical answer.
"""
        
        # Build context section
        context_text = ""
        for i, context in enumerate(contexts, 1):
            context_text += f"\nContext {i}:\nQ: {context.question}\nA: {context.answer}\n"
        
        prompt = f"""
You are an expert agricultural advisor helping farmers with their questions. Use the provided context information to answer the farmer's question accurately and helpfully.

Question: {query}

Relevant Context Information:{context_text}

Instructions:
1. Use the context information above to provide a comprehensive answer
2. If the context doesn't fully answer the question, supplement with your agricultural knowledge
3. Keep your answer practical and actionable for farmers
4. If you mention specific treatments, chemicals, or practices, advise consulting local agricultural extension services
5. Structure your response clearly with bullet points or numbered steps when appropriate
6. Be concise but thorough

Answer:
"""
        return prompt
    
    def generate_response(self, 
                         query: str, 
                         retrieval_method: str = 'hybrid',
                         top_k: int = 3,
                         use_llm: bool = True) -> RAGResponse:
        """
        Generate complete RAG response
        
        Args:
            query: User's question
            retrieval_method: 'vector', 'keyword', or 'hybrid'
            top_k: Number of contexts to retrieve
            use_llm: Whether to use LLM for generation (fallback to simple retrieval)
            
        Returns:
            RAGResponse object with answer and metadata
        """
        start_time = time.time()
        
        # Step 1: Retrieve relevant contexts
        print(f"🔍 Retrieving contexts for: {query}")
        contexts = self.retriever.search(query, method=retrieval_method, top_k=top_k)
        
        # Prepare sources for response
        sources = []
        for context in contexts:
            sources.append({
                'id': context.id,
                'question': context.question,
                'answer': context.answer,
                'score': context.score,
                'method': context.method
            })
        
        if use_llm and self.gemini_api_key:
            # Step 2: Generate response using LLM
            print("🤖 Generating response with Gemini...")
            
            prompt = self._create_rag_prompt(query, contexts)
            generated_answer = self._call_gemini(prompt)
            
            if generated_answer:
                answer = generated_answer
                model_used = self.model_name
            else:
                # Fallback to simple retrieval if LLM fails
                print("⚠️ LLM generation failed, falling back to retrieval only")
                answer = self._create_fallback_answer(query, contexts)
                model_used = "retrieval_only"
        else:
            # Simple retrieval without LLM
            answer = self._create_fallback_answer(query, contexts)
            model_used = "retrieval_only"
        
        response_time = time.time() - start_time
        
        return RAGResponse(
            answer=answer,
            sources=sources,
            query=query,
            retrieval_method=retrieval_method,
            response_time=response_time,
            model_used=model_used
        )
    
    def _create_fallback_answer(self, query: str, contexts: List[RetrievalResult]) -> str:
        """
        Create fallback answer without LLM (simple retrieval)
        
        Args:
            query: User's question
            contexts: Retrieved contexts
            
        Returns:
            Simple concatenated answer
        """
        if not contexts:
            return f"I couldn't find specific information about '{query}' in my knowledge base. Please try rephrasing your question or consult local agricultural extension services."
        
        answer_parts = []
        answer_parts.append(f"Based on my agricultural knowledge base, here's what I found about '{query}':\n")
        
        for i, context in enumerate(contexts, 1):
            answer_parts.append(f"{i}. {context.answer}")
        
        if len(contexts) > 1:
            answer_parts.append("\nThese are the most relevant answers from my database. For specific local conditions and detailed guidance, please consult your local agricultural extension office.")
        
        return "\n\n".join(answer_parts)
    
    def close(self):
        """Close retriever connection"""
        self.retriever.close()

# Complete RAG System Interface
class AgricultureRAGSystem:
    """
    Complete Agriculture RAG System
    Combines retrieval and generation in a simple interface
    """
    
    def __init__(self, db_path: str = "agriculture_rag.db", gemini_api_key: str = None, mode: str = "online"):
        self.mode = mode  # "online" or "offline"
        self.generator = AgricultureRAGGenerator(db_path, gemini_api_key)
    
    def ask(self, question: str, method: str = 'hybrid') -> Dict:
        """
        Ask a question and get a complete RAG response
        
        Args:
            question: User's agricultural question
            method: Retrieval method ('vector', 'keyword', 'hybrid')
            
        Returns:
            Dictionary with answer, sources, and metadata
        """
        use_llm = (self.mode == "online")
        response = self.generator.generate_response(question, retrieval_method=method, use_llm=use_llm)

        
        return {
            'answer': response.answer,
            'sources': response.sources,
            'metadata': {
                'query': response.query,
                'method': response.retrieval_method,
                'response_time': response.response_time,
                'model': response.model_used,
                'num_sources': len(response.sources)
            }
        }
    
    def close(self):
        """Close system"""
        self.generator.close()

# Example usage and testing
def main():
    """Test the complete RAG system"""
    
    # Load environment variables from .env file 
    load_dotenv()
    
    # Get API key from environment
    api_key = os.getenv('GEMINI_API_KEY', None)
    # Or set directly: api_key = "your_api_key_here"
    
    if not api_key:
        print("Please set GEMINI_API_KEY environment variable")
        print("Get your free API key from: https://makersuite.google.com/app/apikey")
        return
    
    # Initialize RAG system
    rag_system = AgricultureRAGSystem(gemini_api_key=api_key)
    
    # Test questions
    test_questions = [
        "How to control aphids in tomato plants?",
    ]
    
    print("Testing Complete Agriculture RAG System")
    print("=" * 60)
    
    for question in test_questions:
        print(f"\n🌱 Question: {question}")
        print("-" * 50)
        
        try:
            # Get RAG response
            response = rag_system.ask(question)
            
            print("🤖 Answer:")
            print(response['answer'])
            print(f"\n📊 Metadata:")
            print(f"  • Response time: {response['metadata']['response_time']:.2f}s")
            print(f"  • Sources used: {response['metadata']['num_sources']}")
            print(f"  • Method: {response['metadata']['method']}")
            print(f"  • Model: {response['metadata']['model']}")
            
            print(f"\n📚 Sources:")
            for i, source in enumerate(response['sources'], 1):
                print(f"  {i}. Score: {source['score']:.3f}")
                print(f"     Q: {source['question'][:80]}...")
                print(f"     A: {source['answer'][:80]}...")
            
        except Exception as e:
            print(f"❌ Error: {e}")
        
        print("\n" + "="*60)
    
    rag_system.close()

if __name__ == "__main__":
    main()