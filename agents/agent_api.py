import os
import sys
import json
from flask import Flask, request, jsonify
from flask_cors import CORS
from datetime import datetime

# Add the project directory to sys.path to import agents
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from retrieval_qa_agent import RetrievalQAAgent

app = Flask(__name__)
# Enable CORS for Django frontend (usually 127.0.0.1:8000)
CORS(app, resources={r"/api/*": {"origins": "*"}})

# Initialize the agent
# Using default values as per ARCHITECTURE.md
print("🚀 Initializing Retrieval QA Agent...")
# Use absolute path for the database to ensure sync with Django
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DB_PATH = os.path.join(BASE_DIR, 'long_term_memory.db')

agent = RetrievalQAAgent(
    lm_studio_url="http://localhost:1234/v1",
    llm_model="qwen/qwen3-vl-4b",
    embedding_model="text-embedding-qwen3-embedding-4b",
    qdrant_host="localhost",
    qdrant_port=6333,
    collection_name="medtech_chunks",
    top_k=3,
    short_term_memory_size=5,
    long_term_memory_db=DB_PATH
)

@app.route('/api/health', methods=['GET'])
def health_check():
    return jsonify({
        "status": "healthy",
        "agent": "RetrievalQAAgent",
        "timestamp": datetime.now().isoformat()
    })

@app.route('/api/chat', methods=['POST'])
def chat():
    data = request.json
    if not data or 'question' not in data:
        return jsonify({"error": "Missing 'question' in request body"}), 400
    
    question = data.get('question')
    print(f"💬 Received question: {question}")
    
    try:
        # Run the agent pipeline
        result = agent.ask(question=question, reformulate_cached=True)
        
        # Format response for frontend
        sources = result.get("sources", [])
        best_source = [sources[0]] if sources else []
        
        response = {
            "question": result.get("question"),
            "original_question": result.get("original_question"),
            "answer": result.get("answer"),
            "sources": best_source,
            "file_paths": result.get("file_paths", []),
            "query_intent": result.get("query_intent"),
            "cache_hit": result.get("cache_hit", False),
            "timestamp": datetime.now().isoformat()
        }
        
        return jsonify(response)
    
    except Exception as e:
        print(f"❌ Error processing chat: {e}")
        return jsonify({"error": str(e)}), 500

if __name__ == '__main__':
    # Run on port 5001 to avoid conflict with Django
    print("✨ Agent API is starting on http://127.0.0.1:5001")
    app.run(host='0.0.0.0', port=5001, debug=False)
