"""
Retrieval and Q&A Agent with Short and Long-term Memory
Retrieves relevant chunks from Qdrant and uses them to answer questions
Includes conversation memory with summarization for context optimization
"""

import httpx
import json
import sqlite3
from typing import List, Dict, Any, Optional, TypedDict
from pathlib import Path
from datetime import datetime
from collections import deque
from concurrent.futures import ThreadPoolExecutor, as_completed

from langgraph.graph import StateGraph, END
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage
from langchain_openai import ChatOpenAI
from qdrant_client import QdrantClient
from qdrant_client.models import Filter, FieldCondition, MatchValue, Query


# Conversation turn structure
class ConversationTurn(TypedDict):
    question: str
    answer: str
    timestamp: str
    sources: List[Dict[str, Any]]


# Agent State for Q&A with Memory and Reasoning
class QAState(TypedDict):
    question: str
    original_question: str  # Original user query before reformulation
    reformulated_queries: List[str]  # Alternative query formulations
    query_intent: str  # Detected intent: factual_lookup, comparison, explanation, etc.
    retrieved_chunks: List[Dict[str, Any]]
    context: str
    reasoning_steps: List[str]  # Logical reasoning steps
    answer: str
    verification: Dict[str, Any]  # Verification and uncertainty handling
    sources: List[Dict[str, Any]]
    file_paths: List[str]  # Local file paths of retrieved data
    relevant_memory: str  # Relevant long-term memory (fetched in parallel)
    retrieval_score: Dict[str, Any]  # Graduated scoring (0-15 points)
    judge_evaluation: Dict[str, Any]  # LLM judge evaluation with detailed feedback
    correction_iteration: int  # Number of correction attempts (0 = first attempt)
    correction_history: List[Dict[str, Any]]  # History of corrections and judge feedback
    retrieval_component_verified: bool  # Whether correct retrieval component is used
    short_term_memory: List[ConversationTurn]  # Recent conversation history
    error: Optional[str]


class RetrievalQAAgent:
    """Agent for retrieval and question answering"""
    
    def __init__(
        self,
        lm_studio_url: str = "http://localhost:1234/v1",
        llm_model: str = "qwen/qwen3-vl-4b",
        embedding_model: str = "text-embedding-qwen3-embedding-4b",
        qdrant_host: str = "localhost",
        qdrant_port: int = 6333,
        collection_name: str = "medtech_chunks",
        top_k: int = 3,  # Reduced from 5 to optimize context size
        short_term_memory_size: int = 5,  # Number of recent turns to keep
        long_term_memory_db: Optional[str] = "long_term_memory.db"  # SQLite database for long-term memory
    ):
        self.lm_studio_url = lm_studio_url
        self.llm_model = llm_model
        self.embedding_model = embedding_model
        self.collection_name = collection_name
        self.top_k = top_k
        self.short_term_memory_size = short_term_memory_size
        self.long_term_memory_db = long_term_memory_db or "long_term_memory.db"
        
        # Initialize memory
        self.short_term_memory: deque = deque(maxlen=short_term_memory_size)
        
        # Initialize SQLite database for long-term memory
        self._init_memory_database()
        
        # Initialize LLM client (LM Studio)
        print(f"Initializing LLM client with model: {llm_model}...")
        self.llm_client = ChatOpenAI(
            base_url=lm_studio_url,
            api_key="lm-studio",
            model=llm_model,
            temperature=0.7,
            max_tokens=1500  # Reduced to leave room for input context (4096 token limit)
        )
        
        # Initialize Qdrant client
        print(f"Connecting to Qdrant at {qdrant_host}:{qdrant_port}...")
        self.qdrant_client = QdrantClient(
            host=qdrant_host,
            port=qdrant_port
        )
        
        # Verify collection exists
        self._verify_collection()
        
        # Build the graph
        self.graph = self._build_graph()
    
    def _init_memory_database(self):
        """Initialize SQLite database for long-term memory storage"""
        try:
            conn = sqlite3.connect(self.long_term_memory_db)
            cursor = conn.cursor()
            
            # Create conversations table
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS conversations (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    question TEXT NOT NULL,
                    answer TEXT NOT NULL,
                    sources TEXT,  -- JSON array of sources
                    timestamp TEXT NOT NULL,
                    topics TEXT,  -- Comma-separated topics/keywords
                    summary TEXT,  -- Brief summary of this conversation turn
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                )
            """)
            
            # Create memory_summaries table for aggregated summaries
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS memory_summaries (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    summary_text TEXT NOT NULL,
                    topics TEXT,  -- Topics covered in this summary
                    conversation_ids TEXT,  -- JSON array of conversation IDs summarized
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                )
            """)
            
            # Create qa_cache table for question-answer caching
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS qa_cache (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    question TEXT NOT NULL,
                    question_embedding BLOB,  -- Serialized numpy array of embedding
                    answer TEXT NOT NULL,
                    sources TEXT,  -- JSON array of sources
                    retrieval_context TEXT,  -- Cached retrieval context for reformulation
                    retrieved_chunks TEXT,  -- JSON array of retrieved chunks
                    timestamp TEXT NOT NULL,
                    hit_count INTEGER DEFAULT 1,
                    last_accessed TEXT,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                )
            """)
            
            # Create indexes for fast retrieval
            cursor.execute("CREATE INDEX IF NOT EXISTS idx_conversations_timestamp ON conversations(timestamp)")
            cursor.execute("CREATE INDEX IF NOT EXISTS idx_conversations_topics ON conversations(topics)")
            cursor.execute("CREATE INDEX IF NOT EXISTS idx_summaries_topics ON memory_summaries(topics)")
            cursor.execute("CREATE INDEX IF NOT EXISTS idx_qa_cache_timestamp ON qa_cache(timestamp)")
            cursor.execute("CREATE INDEX IF NOT EXISTS idx_qa_cache_hit_count ON qa_cache(hit_count)")
            cursor.execute("CREATE INDEX IF NOT EXISTS idx_qa_cache_last_accessed ON qa_cache(last_accessed)")
            
            conn.commit()
            conn.close()
            
            # Count existing entries
            conn = sqlite3.connect(self.long_term_memory_db)
            cursor = conn.cursor()
            cursor.execute("SELECT COUNT(*) FROM conversations")
            conv_count = cursor.fetchone()[0]
            cursor.execute("SELECT COUNT(*) FROM qa_cache")
            cache_count = cursor.fetchone()[0]
            conn.close()
            
            if conv_count > 0 or cache_count > 0:
                print(f"✅ Initialized memory database ({conv_count} conversations, {cache_count} cached Q&A)")
            else:
                print(f"✅ Initialized memory database (empty)")
                
        except Exception as e:
            print(f"⚠️  Error initializing memory database: {e}")
    
    def _get_relevant_memory(self, question: str, context: str = "") -> str:
        """Fast retrieval of relevant long-term memory based on conversation context"""
        try:
            conn = sqlite3.connect(self.long_term_memory_db)
            cursor = conn.cursor()
            
            # Extract keywords from question for topic matching
            question_lower = question.lower()
            keywords = [word for word in question_lower.split() if len(word) > 3]
            
            # Build query to find relevant conversations
            # Priority: 1) Topic match, 2) Recent conversations, 3) Keyword match in question/answer
            query = """
                SELECT question, answer, topics, summary, timestamp
                FROM conversations
                WHERE 
                    topics LIKE ? OR
                    question LIKE ? OR
                    answer LIKE ? OR
                    summary LIKE ?
                ORDER BY timestamp DESC
                LIMIT 10
            """
            
            # Search for each keyword
            results = []
            seen_questions = set()
            
            for keyword in keywords[:5]:  # Limit to 5 keywords for speed
                pattern = f"%{keyword}%"
                cursor.execute(query, (pattern, pattern, pattern, pattern))
                rows = cursor.fetchall()
                
                for row in rows:
                    q, a, topics, summary, ts = row
                    if q not in seen_questions:
                        results.append({
                            "question": q,
                            "answer": a[:200],  # Truncate for speed
                            "topics": topics,
                            "summary": summary,
                            "timestamp": ts
                        })
                        seen_questions.add(q)
            
            conn.close()
            
            # If we have results, summarize them quickly
            if results:
                # Use summaries if available, otherwise use truncated Q&A
                memory_parts = []
                for r in results[:5]:  # Limit to 5 most relevant
                    if r.get("summary"):
                        memory_parts.append(r["summary"])
                    else:
                        memory_parts.append(f"Q: {r['question'][:80]} A: {r['answer'][:100]}")
                
                return " | ".join(memory_parts)
            
            return ""
            
        except Exception as e:
            print(f"⚠️  Error retrieving relevant memory: {e}")
            return ""
    
    def _save_conversation_turn(self, turn: ConversationTurn, topics: Optional[List[str]] = None):
        """Save conversation turn to SQLite database"""
        try:
            conn = sqlite3.connect(self.long_term_memory_db)
            cursor = conn.cursor()
            
            # Extract topics from question if not provided
            if not topics:
                question_lower = turn['question'].lower()
                # Simple keyword extraction (can be enhanced)
                keywords = [word for word in question_lower.split() if len(word) > 3][:5]
                topics = keywords
            
            topics_str = ",".join(topics) if topics else ""
            sources_json = json.dumps(turn.get('sources', []))
            
            # Generate brief summary (can be enhanced with LLM later)
            summary = f"{turn['question'][:100]} -> {turn['answer'][:150]}"
            
            cursor.execute("""
                INSERT INTO conversations (question, answer, sources, timestamp, topics, summary)
                VALUES (?, ?, ?, ?, ?, ?)
            """, (
                turn['question'],
                turn['answer'],
                sources_json,
                turn['timestamp'],
                topics_str,
                summary
            ))
            
            conn.commit()
            conn.close()
            
        except Exception as e:
            print(f"⚠️  Error saving conversation turn: {e}")
    
    
    def _cosine_similarity(self, vec1: List[float], vec2: List[float]) -> float:
        """Calculate cosine similarity between two vectors"""
        try:
            import numpy as np
            a = np.array(vec1)
            b = np.array(vec2)
            return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))
        except Exception as e:
            print(f"⚠️  Error calculating cosine similarity: {e}")
            return 0.0
    
    def _serialize_embedding(self, embedding: List[float]) -> bytes:
        """Serialize embedding to bytes for storage"""
        try:
            import numpy as np
            return np.array(embedding, dtype=np.float32).tobytes()
        except Exception as e:
            print(f"⚠️  Error serializing embedding: {e}")
            return b""
    
    def _deserialize_embedding(self, blob: bytes) -> List[float]:
        """Deserialize embedding from bytes"""
        try:
            import numpy as np
            return np.frombuffer(blob, dtype=np.float32).tolist()
        except Exception as e:
            print(f"⚠️  Error deserializing embedding: {e}")
            return []
    
    def _check_qa_cache(self, question: str, similarity_threshold: float = 0.95) -> Optional[Dict[str, Any]]:
        """Check if a similar question exists in cache"""
        try:
            # Embed the question
            question_embedding = self._embed_query(question)
            
            conn = sqlite3.connect(self.long_term_memory_db)
            cursor = conn.cursor()
            
            # Get all cached questions with embeddings
            cursor.execute("""
                SELECT id, question, question_embedding, answer, sources, 
                       retrieval_context, retrieved_chunks, hit_count
                FROM qa_cache
                WHERE question_embedding IS NOT NULL
            """)
            
            rows = cursor.fetchall()
            conn.close()
            
            if not rows:
                return None
            
            # Find most similar question
            best_match = None
            best_similarity = 0.0
            
            for row in rows:
                cache_id, cached_q, embedding_blob, answer, sources, context, chunks, hit_count = row
                
                if embedding_blob:
                    cached_embedding = self._deserialize_embedding(embedding_blob)
                    if cached_embedding:
                        similarity = self._cosine_similarity(question_embedding, cached_embedding)
                        
                        if similarity > best_similarity and similarity >= similarity_threshold:
                            best_similarity = similarity
                            best_match = {
                                "id": cache_id,
                                "question": cached_q,
                                "answer": answer,
                                "sources": json.loads(sources) if sources else [],
                                "retrieval_context": context,
                                "retrieved_chunks": json.loads(chunks) if chunks else [],
                                "similarity": similarity,
                                "hit_count": hit_count
                            }
            
            if best_match:
                # Update hit count and last accessed
                self._update_cache_hit(best_match["id"])
                print(f"💾 Cache hit! Similarity: {best_similarity:.4f} (question: '{best_match['question'][:60]}...')")
                return best_match
            
            return None
            
        except Exception as e:
            print(f"⚠️  Error checking cache: {e}")
            return None
    
    def _update_cache_hit(self, cache_id: int):
        """Update cache hit count and last accessed time"""
        try:
            conn = sqlite3.connect(self.long_term_memory_db)
            cursor = conn.cursor()
            
            cursor.execute("""
                UPDATE qa_cache 
                SET hit_count = hit_count + 1,
                    last_accessed = ?
                WHERE id = ?
            """, (datetime.now().isoformat(), cache_id))
            
            conn.commit()
            conn.close()
        except Exception as e:
            print(f"⚠️  Error updating cache hit: {e}")
    
    def _store_in_qa_cache(
        self, 
        question: str, 
        answer: str, 
        sources: List[Dict[str, Any]],
        retrieval_context: str,
        retrieved_chunks: List[Dict[str, Any]]
    ):
        """Store question-answer pair in cache"""
        try:
            # Embed the question
            question_embedding = self._embed_query(question)
            embedding_blob = self._serialize_embedding(question_embedding)
            
            conn = sqlite3.connect(self.long_term_memory_db)
            cursor = conn.cursor()
            
            cursor.execute("""
                INSERT INTO qa_cache 
                (question, question_embedding, answer, sources, retrieval_context, 
                 retrieved_chunks, timestamp, last_accessed)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                question,
                embedding_blob,
                answer,
                json.dumps(sources),
                retrieval_context,
                json.dumps(retrieved_chunks),
                datetime.now().isoformat(),
                datetime.now().isoformat()
            ))
            
            conn.commit()
            conn.close()
            
            print(f"💾 Stored in Q&A cache")
            
        except Exception as e:
            print(f"⚠️  Error storing in cache: {e}")
    
    def _summarize_relevant_memory(self, question: str, context: str = "") -> str:
        """Summarize relevant memory based on current conversation context"""
        # Fast retrieval first
        relevant_memory = self._get_relevant_memory(question, context)
        
        if not relevant_memory:
            return ""
        
        # If memory is short enough, return directly
        if len(relevant_memory) <= 300:
            return relevant_memory
        
        # Otherwise, summarize using LLM (but keep it fast)
        try:
            system_message = SystemMessage(
                content="Summarize relevant past conversations concisely. Keep under 200 chars."
            )
            
            user_message = HumanMessage(
                content=f"Summarize this relevant memory for context:\n\n{relevant_memory[:500]}"
            )
            
            response = self.llm_client.invoke([system_message, user_message])
            summary = response.content if hasattr(response, 'content') else str(response)
            
            return summary[:300]  # Hard limit
            
        except Exception as e:
            print(f"⚠️  Error summarizing memory: {e}")
            # Fallback: return truncated memory
            return relevant_memory[:300]
    
    def _summarize_memory(self, conversation_turns: List[ConversationTurn]) -> str:
        """Summarize conversation turns for long-term memory"""
        if not conversation_turns:
            return ""
        
        # Build conversation history
        conversation_text = ""
        for turn in conversation_turns:
            conversation_text += f"Q: {turn['question']}\nA: {turn['answer']}\n\n"
        
        # Summarize using LLM
        try:
            system_message = SystemMessage(
                content="""You are a memory summarization system. Your task is to create a concise summary 
of the conversation that captures:
1. Key topics discussed
2. Important facts and information
3. User preferences or patterns
4. Context that might be useful for future conversations

Keep the summary concise but informative. Focus on what would be useful to remember for future questions."""
            )
            
            user_message = HumanMessage(
                content=f"""Please summarize the following conversation for long-term memory:

{conversation_text}

Create a concise summary that captures the essential information."""
            )
            
            response = self.llm_client.invoke([system_message, user_message])
            summary = response.content if hasattr(response, 'content') else str(response)
            
            return summary
        except Exception as e:
            print(f"⚠️  Error summarizing memory: {e}")
            return ""
    
    def _update_long_term_memory(self):
        """
        Update long-term memory by saving recent turns to SQLite.
        Note: This is now largely redundant as update_memory saves every turn,
        but we keep it for consistency or manual maintenance.
        """
        if len(self.short_term_memory) < 1:
            return
        
        # Save last turn only to avoid duplication when called frequently
        turn = self.short_term_memory[-1]
        
        # Extract topics from question
        question_words = turn['question'].lower().split()
        topics = [w for w in question_words if len(w) > 3][:5]
        self._save_conversation_turn(turn, topics)
        
        print(f"💾 Saved current turn to long-term memory")
    
    def _estimate_tokens(self, text: str) -> int:
        """Rough token estimation (1 token ≈ 4 characters)"""
        return len(text) // 4
    
    def _truncate_to_token_limit(self, text: str, max_tokens: int) -> str:
        """Truncate text to approximately fit within token limit"""
        max_chars = max_tokens * 4
        if len(text) <= max_chars:
            return text
        return text[:max_chars] + "..."
    
    def _allocate_token_budget(
        self,
        question: str,
        context: str,
        reasoning_steps: List[str],
        short_memory_text: str,
        long_memory_text: str,
        max_total_tokens: int = 2500
    ) -> Dict[str, str]:
        """
        Intelligently allocate token budget with priority:
        1. Question (required)
        2. Retrieval context (highest priority)
        3. Short-term memory (medium priority)
        4. Long-term memory (lowest priority)
        """
        # Calculate current token usage
        question_tokens = self._estimate_tokens(question)
        context_tokens = self._estimate_tokens(context)
        reasoning_tokens = sum(self._estimate_tokens(step) for step in reasoning_steps[:3])  # Max 3 steps
        short_memory_tokens = self._estimate_tokens(short_memory_text)
        long_memory_tokens = self._estimate_tokens(long_memory_text)
        
        # Reserve tokens for formatting and system message
        formatting_overhead = 200
        available_tokens = max_total_tokens - formatting_overhead
        
        # Allocate tokens with priority
        allocated = {
            "question": question,  #Always include full question
            "context": context,
            "reasoning": reasoning_steps[:3],  # Max 3 steps
            "short_memory": short_memory_text,
            "long_memory": long_memory_text
        }
        
        # Calculate if we're over budget
        total_used = question_tokens + context_tokens + reasoning_tokens + short_memory_tokens + long_memory_tokens
        
        if total_used <= available_tokens:
            # We're within budget, use everything
            return allocated
        
        # Over budget - prioritize retrieval content
        print(f"⚠️  Token budget exceeded ({total_used}/{available_tokens}), applying intelligent truncation...")
        
        # Priority 1: Keep question intact
        remaining = available_tokens - question_tokens - reasoning_tokens
        
        # Priority 2: Allocate most tokens to retrieval context (60% of remaining)
        context_budget = int(remaining * 0.6)
        if context_tokens > context_budget:
            allocated["context"] = self._truncate_to_token_limit(context, context_budget)
            print(f"  📉 Truncated context: {context_tokens} → {context_budget} tokens")
        
        # Priority 3: Short-term memory (25% of remaining)
        short_memory_budget = int(remaining * 0.25)
        if short_memory_tokens > short_memory_budget:
            allocated["short_memory"] = self._truncate_to_token_limit(short_memory_text, short_memory_budget)
            print(f"  📉 Truncated short memory: {short_memory_tokens} → {short_memory_budget} tokens")
        
        # Priority 4: Long-term memory (15% of remaining)
        long_memory_budget = int(remaining * 0.15)
        if long_memory_tokens > long_memory_budget:
            allocated["long_memory"] = self._truncate_to_token_limit(long_memory_text, long_memory_budget)
            print(f"  📉 Truncated long memory: {long_memory_tokens} → {long_memory_budget} tokens")
        
        return allocated
    
    def _format_short_term_memory(self) -> str:
        """Format short-term memory for prompt context (optimized for token limit)"""
        if not self.short_term_memory:
            return ""
        
        memory_parts = []
        max_answer_length = 100  # Reduced from 200 to save tokens
        # Only include last 2-3 turns to save tokens
        recent_turns = list(self.short_term_memory)[-2:] if len(self.short_term_memory) > 2 else list(self.short_term_memory)
        
        for idx, turn in enumerate(recent_turns, 1):
            question = turn['question'][:80] if len(turn['question']) > 80 else turn['question']
            answer = turn['answer'][:max_answer_length] if len(turn['answer']) > max_answer_length else turn['answer']
            memory_parts.append(
                f"Q{idx}: {question}\nA{idx}: {answer}"
            )
        
        return "\n".join(memory_parts)
    
    def _verify_collection(self):
        """Verify that the Qdrant collection exists"""
        try:
            collections = self.qdrant_client.get_collections().collections
            collection_names = [col.name for col in collections]
            
            if self.collection_name not in collection_names:
                raise ValueError(
                    f"Collection '{self.collection_name}' does not exist in Qdrant. "
                    f"Please run the data detection agent first to populate the collection."
                )
            else:
                collection_info = self.qdrant_client.get_collection(self.collection_name)
                count = collection_info.points_count
                print(f"✅ Connected to collection '{self.collection_name}' ({count} points)")
        except Exception as e:
            print(f"❌ Error connecting to Qdrant: {e}")
            raise
    
    def _build_graph(self) -> StateGraph:
        """Build the LangGraph workflow for Q&A with memory, reasoning, verification, and judging"""
        workflow = StateGraph(QAState)
        
        # Add nodes
        workflow.add_node("understand_query", self.understand_and_reformulate_query)
        workflow.add_node("retrieve", self.retrieve_chunks)
        workflow.add_node("verify_retrieval", self.verify_retrieval_component)
        workflow.add_node("parallel_prep", self.parallel_preparation)  # Parallel: file paths + memory
        workflow.add_node("calculate_score", self.calculate_retrieval_score)
        workflow.add_node("reason", self.reason_about_context)
        workflow.add_node("generate_answer", self.generate_answer)
        workflow.add_node("verify_answer", self.verify_answer)
        workflow.add_node("judge_answer", self.judge_answer)
        workflow.add_node("correct_answer", self.correct_answer)  # Correction based on judge feedback
        workflow.add_node("update_memory", self.update_memory)
        
        # Set entry point
        workflow.set_entry_point("understand_query")
        
        # Add edges
        workflow.add_edge("understand_query", "retrieve")
        workflow.add_edge("retrieve", "verify_retrieval")
        workflow.add_edge("verify_retrieval", "parallel_prep")
        workflow.add_edge("parallel_prep", "calculate_score")
        workflow.add_edge("calculate_score", "reason")
        workflow.add_edge("reason", "generate_answer")
        workflow.add_edge("generate_answer", "verify_answer")
        workflow.add_edge("verify_answer", "judge_answer")
        
        # Conditional edge: judge decides if correction is needed
        workflow.add_conditional_edges(
            "judge_answer",
            self._should_correct_answer,
            {
                "correct": "correct_answer",
                "approve": "update_memory"
            }
        )
        
        # After correction, go back to generate_answer (max 2 iterations total)
        workflow.add_edge("correct_answer", "generate_answer")
        workflow.add_edge("update_memory", END)
        
        return workflow.compile()
    
    def understand_and_reformulate_query(self, state: QAState) -> QAState:
        """
        Expert query understanding and reformulation for better retrieval.
        Analyzes intent, expands abbreviations, and generates optimized queries.
        """
        original_question = state.get("original_question", state["question"])
        
        print(f"🔍 Analyzing and reformulating query...")
        
        try:
            # Expert prompt for query understanding
            system_message = SystemMessage(
                content="""You are a query understanding expert for a medical/academic RAG system. Analyze the user's question to:

1. **Identify Intent**: factual_lookup, comparison, explanation, procedure, temporal, list_request
2. **Extract Key Info**: entities, medical terms, time references, implicit requirements
3. **Reformulate Query**: Expand abbreviations, add specificity, use precise terminology
4. **Generate Alternatives**: Create 1-2 alternative phrasings for different retrieval angles

Output JSON format:
{
    "intent": "factual_lookup",
    "entities": ["exam", "date"],
    "primary_query": "What are the specific dates and times for upcoming examinations?",
    "alternative_queries": ["When will the exams take place?"],
    "reasoning": "User wants exam schedule information"
}

Examples:
- "when exam?" → "What are the dates and times for the upcoming examinations?"
- "best doctor cardio" → "Which cardiologists are recommended and what are their areas of specialization?"
- "how register?" → "What is the step-by-step student registration process?"
"""
            )
            
            user_message = HumanMessage(
                content=f"""Analyze and reformulate this query:

Original: "{original_question}"

Provide query understanding and reformulation in JSON format."""
            )
            
            response = self.llm_client.invoke([system_message, user_message])
            response_text = response.content if hasattr(response, 'content') else str(response)
            
            # Parse JSON response
            try:
                # Extract JSON from response (handle markdown code blocks)
                if "```json" in response_text:
                    json_str = response_text.split("```json")[1].split("```")[0].strip()
                elif "```" in response_text:
                    json_str = response_text.split("```")[1].split("```")[0].strip()
                else:
                    json_str = response_text.strip()
                
                understanding = json.loads(json_str)
                
                primary_query = understanding.get("primary_query", original_question)
                alternative_queries = understanding.get("alternative_queries", [])
                intent = understanding.get("intent", "unknown")
                
                print(f"  Intent: {intent}")
                print(f"  Primary: {primary_query[:80]}...")
                if alternative_queries:
                    print(f"  Alternatives: {len(alternative_queries)}")
                
                return {
                    **state,
                    "original_question": original_question,
                    "question": primary_query,  # Use reformulated as primary
                    "reformulated_queries": alternative_queries,
                    "query_intent": intent
                }
                
            except json.JSONDecodeError as e:
                print(f"  ⚠️ Failed to parse JSON, using fallback reformulation")
                # Fallback: simple cleanup
                cleaned = original_question.strip().capitalize()
                if not cleaned.endswith("?"):
                    cleaned += "?"
                
                return {
                    **state,
                    "original_question": original_question,
                    "question": cleaned,
                    "reformulated_queries": [],
                    "query_intent": "unknown"
                }
        
        except Exception as e:
            print(f"⚠️ Error in query reformulation: {e}, using original query")
            return {
                **state,
                "original_question": original_question,
                "question": original_question,
                "reformulated_queries": [],
                "query_intent": "unknown",
                "error": f"Query reformulation error: {str(e)}"
            }
    
    def parallel_preparation(self, state: QAState) -> QAState:
        """Parallel preparation: get file paths and fetch relevant memory simultaneously"""
        question = state.get("question", "")
        retrieved_chunks = state.get("retrieved_chunks", [])
        
        print(f"⚡ Parallel preparation (file paths + memory retrieval)...")
        
        def get_paths():
            """Get file paths in parallel"""
            try:
                file_paths = []
                seen_paths = set()
                
                for chunk in retrieved_chunks:
                    file_path = chunk.get("file_path", "")
                    if file_path and file_path not in seen_paths:
                        path_obj = Path(file_path)
                        
                        if path_obj.is_absolute():
                            if path_obj.exists():
                                file_paths.append(str(path_obj))
                                seen_paths.add(file_path)
                        else:
                            possible_locations = [
                                Path("data_cleaned") / file_path,
                                Path("data") / file_path,
                                path_obj
                            ]
                            
                            for loc in possible_locations:
                                if loc.exists():
                                    file_paths.append(str(loc.absolute()))
                                    seen_paths.add(file_path)
                                    break
                            else:
                                file_name = chunk.get("file_name", "")
                                if file_name:
                                    data_cleaned = Path("data_cleaned")
                                    if data_cleaned.exists():
                                        for found_file in data_cleaned.rglob(file_name):
                                            abs_path = str(found_file.absolute())
                                            if abs_path not in seen_paths:
                                                file_paths.append(abs_path)
                                                seen_paths.add(file_path)
                                                break
                return file_paths
            except Exception as e:
                print(f"  ⚠️  Error getting file paths: {e}")
                return []
        
        def get_memory():
            """Get relevant memory in parallel"""
            try:
                return self._get_relevant_memory(question, state.get("context", ""))
            except Exception as e:
                print(f"  ⚠️  Error getting memory: {e}")
                return ""
        
        # Execute both operations in parallel
        with ThreadPoolExecutor(max_workers=2) as executor:
            paths_future = executor.submit(get_paths)
            memory_future = executor.submit(get_memory)
            
            # Wait for both to complete
            file_paths = paths_future.result()
            relevant_memory = memory_future.result()
        
        print(f"✅ Parallel preparation complete (found {len(file_paths)} paths, {len(relevant_memory)} chars memory)")
        
        return {
            **state,
            "file_paths": file_paths,
            "relevant_memory": relevant_memory  # Store for later use
        }
    
    def _embed_query(self, text: str) -> List[float]:
        """Embed query text using LM Studio API"""
        if not isinstance(text, str):
            text = str(text)
        
        try:
            response = httpx.post(
                f"{self.lm_studio_url}/embeddings",
                json={
                    "model": self.embedding_model,
                    "input": text
                },
                headers={
                    "Content-Type": "application/json"
                },
                timeout=60.0
            )
            response.raise_for_status()
            result = response.json()
            
            if "data" in result and len(result["data"]) > 0:
                return result["data"][0]["embedding"]
            else:
                raise ValueError(f"Unexpected response format: {result}")
        except httpx.HTTPStatusError as e:
            error_detail = e.response.text if e.response else str(e)
            raise Exception(f"HTTP error calling embedding API: {e.response.status_code} - {error_detail}")
        except httpx.RequestError as e:
            raise Exception(f"Request error calling embedding API: {e}")
        except Exception as e:
            raise Exception(f"Error embedding query: {e}")
    
    def _resolve_data_cleaned_path(self, file_name: str, file_path: str) -> Optional[str]:
        """Resolve file_name to path under data_cleaned (e.g. test.png -> data_cleaned/.../test.json)."""
        if not file_name:
            return None
        data_cleaned_root = Path("data_cleaned")
        if not data_cleaned_root.exists():
            return None
        base = Path(file_name).stem
        for ext in (".json", Path(file_name).suffix):
            for p in data_cleaned_root.rglob(base + ext):
                return str(p)
        return None
    
    def retrieve_chunks(self, state: QAState) -> QAState:
        """Context-aware retrieval with multi-modal support"""
        question = state["question"]
        print(f"🔍 Context-aware retrieval for: {question[:100]}...")
        
        try:
            # Enhanced query: include question + context from memory
            short_memory = self._format_short_term_memory()
            enhanced_query = question
            if short_memory:
                enhanced_query = f"{question}\n\nContext from previous conversation:\n{short_memory}"
            
            # Embed the enhanced query
            query_embedding = self._embed_query(enhanced_query)
            
            # Multi-stage retrieval: initial search
            search_results = self.qdrant_client.query_points(
                collection_name=self.collection_name,
                query=query_embedding,
                limit=self.top_k * 2,  # Get more candidates
                with_payload=True
            )
            
            # Extract chunks with multi-modal awareness
            retrieved_chunks = []
            chunk_types_found = set()
            
            for point in search_results.points:
                payload = point.payload
                chunk_type = payload.get("chunk_type", "unknown")
                chunk_types_found.add(chunk_type)
                
                chunk_data = {
                    "chunk_id": payload.get("chunk_id"),
                    "file_name": payload.get("file_name"),
                    "file_path": payload.get("file_path"),
                    "chunk_type": chunk_type,
                    "content": payload.get("content", ""),
                    "description": payload.get("description", ""),
                    "score": point.score,
                    "metadata": {k: v for k, v in payload.items() 
                               if k not in ["content", "description", "chunk_id", "file_name", "file_path", "chunk_type"]}
                }
                retrieved_chunks.append(chunk_data)
            
            # Re-rank by relevance and diversity (ensure multi-modal coverage)
            # Sort by score, but ensure we have diverse chunk types
            retrieved_chunks.sort(key=lambda x: x["score"], reverse=True)
            
            # Select top-k with diversity
            final_chunks = []
            type_counts = {}
            for chunk in retrieved_chunks:
                chunk_type = chunk["chunk_type"]
                if len(final_chunks) < self.top_k:
                    # Allow at least one of each type if available
                    if chunk_type not in type_counts or type_counts[chunk_type] < 2:
                        final_chunks.append(chunk)
                        type_counts[chunk_type] = type_counts.get(chunk_type, 0) + 1
                    elif len(final_chunks) < self.top_k:
                        final_chunks.append(chunk)
                        type_counts[chunk_type] = type_counts.get(chunk_type, 0) + 1
            
            
            # Build structured context with multi-modal awareness
            # NO LONGER TRUNCATING DESCRIPTIONS - use full descriptions for better context
            context_parts = []
            max_chunk_content = 500  # Increased from 200 for better context
            
            for idx, chunk in enumerate(final_chunks, 1):
                chunk_type_label = {
                    "image": "📷",
                    "pdf_page": "📄",
                    "audio_text": "🎵"
                }.get(chunk["chunk_type"], chunk["chunk_type"])
                
                # Use full descriptions (no truncation here, will manage in token allocation)
                desc = chunk.get('description', '')
                content = chunk.get('content', '')[:max_chunk_content]
                
                context_parts.append(
                    f"[{idx}] {chunk_type_label} {chunk['file_name']}\n"
                    f"Desc: {desc}\n"
                    f"Content: {content}\n"
                    f"Score: {chunk['score']:.3f}"
                )
            
            context = "\n---\n".join(context_parts)
            
            # Resolve data_cleaned paths for source display (e.g. test.png -> data_cleaned/.../test.json)
            sources = []
            for chunk in final_chunks:
                resolved = self._resolve_data_cleaned_path(chunk.get("file_name", ""), chunk.get("file_path", ""))
                sources.append({
                    "file_name": chunk["file_name"],
                    "file_path": chunk["file_path"],
                    "chunk_type": chunk["chunk_type"],
                    "score": chunk["score"],
                    "data_cleaned_path": resolved,
                })
            
            print(f"✅ Retrieved {len(final_chunks)} chunks ({len(chunk_types_found)} types: {', '.join(chunk_types_found)})")
            
            return {
                **state,
                "retrieved_chunks": final_chunks,
                "context": context,
                "sources": sources
            }
            
        except Exception as e:
            error_msg = f"Error retrieving chunks: {str(e)}"
            print(f"❌ {error_msg}")
            return {
                **state,
                "error": error_msg,
                "retrieved_chunks": [],
                "context": "",
                "reasoning_steps": [],
                "verification": {},
                "file_paths": [],
                "retrieval_score": {"total": 0, "breakdown": {}},
                "judge_evaluation": {},
                "retrieval_component_verified": False
            }
    
    def verify_retrieval_component(self, state: QAState) -> QAState:
        """Verify that the correct retrieval component is being used"""
        retrieved_chunks = state.get("retrieved_chunks", [])
        question = state.get("question", "")
        
        print(f"🔍 Verifying retrieval component...")
        
        try:
            # Check if we're using semantic search (vector similarity) vs keyword search
            # Verify Qdrant is being used (not simple keyword matching)
            verification_criteria = {
                "using_vector_search": True,  # We use embeddings, so this is always true
                "using_qdrant": True,  # We use Qdrant client
                "has_embeddings": len(retrieved_chunks) > 0,
                "has_relevance_scores": all("score" in chunk for chunk in retrieved_chunks),
                "context_aware": True,  # We include memory in query
                "multi_modal": len(set(chunk.get("chunk_type", "") for chunk in retrieved_chunks)) > 1 if retrieved_chunks else False
            }
            
            all_verified = all(verification_criteria.values())
            
            print(f"✅ Retrieval component verification: {'PASSED' if all_verified else 'PARTIAL'}")
            if not all_verified:
                failed = [k for k, v in verification_criteria.items() if not v]
                print(f"   Failed checks: {', '.join(failed)}")
            
            return {
                **state,
                "retrieval_component_verified": all_verified,
                "verification": {**state.get("verification", {}), "retrieval_checks": verification_criteria}
            }
            
        except Exception as e:
            print(f"⚠️  Error verifying retrieval component: {e}")
            return {
                **state,
                "retrieval_component_verified": False
            }
    
    def calculate_retrieval_score(self, state: QAState) -> QAState:
        """Calculate graduated retrieval score (0-15 points)"""
        retrieved_chunks = state.get("retrieved_chunks", [])
        question = state.get("question", "")
        context = state.get("context", "")
        verification = state.get("verification", {})
        
        print(f"📊 Calculating retrieval quality score...")
        
        try:
            score_breakdown = {}
            total_score = 0
            
            # 1. Context-aware retrieval (3 points)
            # - Uses conversation history: 1 point
            # - Enhanced query with context: 1 point
            # - Multi-modal diversity: 1 point
            context_aware_score = 0
            if state.get("short_term_memory"):
                context_aware_score += 1  # Uses conversation history
            if len(retrieved_chunks) > 0:
                context_aware_score += 1  # Enhanced query
                chunk_types = set(chunk.get("chunk_type", "") for chunk in retrieved_chunks)
                if len(chunk_types) > 1:
                    context_aware_score += 1  # Multi-modal diversity
            score_breakdown["context_aware_retrieval"] = context_aware_score
            total_score += context_aware_score
            
            # 2. Logical reasoning steps (3 points)
            # - Has reasoning steps: 1 point
            # - Multiple reasoning steps: 1 point
            # - Logical connections identified: 1 point
            reasoning_score = 0
            reasoning_steps = state.get("reasoning_steps", [])
            if reasoning_steps:
                reasoning_score += 1  # Has reasoning
                if len(reasoning_steps) >= 3:
                    reasoning_score += 1  # Multiple steps
                if any("connection" in step.lower() or "relate" in step.lower() for step in reasoning_steps):
                    reasoning_score += 1  # Logical connections
            score_breakdown["logical_reasoning"] = reasoning_score
            total_score += reasoning_score
            
            # 3. Grounded answers referencing stored data (3 points)
            # - References sources: 1 point
            # - Cites specific chunks: 1 point
            # - Accurate citations: 1 point
            grounded_score = 0
            if retrieved_chunks:
                grounded_score += 1  # Has sources
                if len(retrieved_chunks) >= 2:
                    grounded_score += 1  # Multiple sources
                citations_verified = verification.get("citations_verified", "")
                if "verified" in citations_verified.lower() or "accurate" in citations_verified.lower():
                    grounded_score += 1  # Accurate citations
            score_breakdown["grounded_answers"] = grounded_score
            total_score += grounded_score
            
            # 4. Built-in verification or uncertainty handling (3 points)
            # - Has verification: 1 point
            # - Confidence scoring: 1 point
            # - Uncertainty handling: 1 point
            verification_score = 0
            if verification:
                verification_score += 1  # Has verification
                if "confidence" in verification:
                    verification_score += 1  # Confidence scoring
                if verification.get("uncertainties") and verification.get("uncertainties") != "None":
                    verification_score += 1  # Uncertainty handling
            score_breakdown["verification_uncertainty"] = verification_score
            total_score += verification_score
            
            # 5. Retrieval quality (3 points)
            # - High relevance scores: 1 point
            avg_score = sum(chunk.get("score", 0) for chunk in retrieved_chunks) / len(retrieved_chunks) if retrieved_chunks else 0
            retrieval_quality_score = 0
            if avg_score > 0.7:
                retrieval_quality_score += 1  # High relevance
            if avg_score > 0.8:
                retrieval_quality_score += 1  # Very high relevance
            if len(retrieved_chunks) >= 3:
                retrieval_quality_score += 1  # Sufficient chunks
            score_breakdown["retrieval_quality"] = retrieval_quality_score
            total_score += retrieval_quality_score
            
            # Cap at 15
            total_score = min(total_score, 15)
            
            print(f"✅ Retrieval Score: {total_score}/15")
            print(f"   Breakdown: {score_breakdown}")
            
            return {
                **state,
                "retrieval_score": {
                    "total": total_score,
                    "max": 15,
                    "breakdown": score_breakdown,
                    "percentage": round((total_score / 15) * 100, 1)
                }
            }
            
        except Exception as e:
            print(f"⚠️  Error calculating score: {e}")
            return {
                **state,
                "retrieval_score": {"total": 0, "breakdown": {}, "error": str(e)}
            }
    
    def get_file_paths(self, state: QAState) -> QAState:
        """Get local file paths of retrieved data"""
        retrieved_chunks = state.get("retrieved_chunks", [])
        
        print(f"📁 Retrieving local file paths...")
        
        try:
            file_paths = []
            seen_paths = set()
            
            for chunk in retrieved_chunks:
                file_path = chunk.get("file_path", "")
                if file_path and file_path not in seen_paths:
                    # Try to find the file in data_cleaned folder
                    path_obj = Path(file_path)
                    
                    # Check if it's already an absolute path or relative
                    if path_obj.is_absolute():
                        if path_obj.exists():
                            file_paths.append(str(path_obj))
                            seen_paths.add(file_path)
                    else:
                        # Try common locations
                        possible_locations = [
                            Path("data_cleaned") / file_path,
                            Path("data") / file_path,
                            path_obj  # Original path
                        ]
                        
                        for loc in possible_locations:
                            if loc.exists():
                                file_paths.append(str(loc.absolute()))
                                seen_paths.add(file_path)
                                break
                        else:
                            # If not found, try to find by filename in data_cleaned
                            file_name = chunk.get("file_name", "")
                            if file_name:
                                # Search in data_cleaned recursively
                                data_cleaned = Path("data_cleaned")
                                if data_cleaned.exists():
                                    for found_file in data_cleaned.rglob(file_name):
                                        abs_path = str(found_file.absolute())
                                        if abs_path not in seen_paths:
                                            file_paths.append(abs_path)
                                            seen_paths.add(file_path)
                                            break
            
            print(f"✅ Found {len(file_paths)} local file paths")
            
            return {
                **state,
                "file_paths": file_paths
            }
            
        except Exception as e:
            print(f"⚠️  Error getting file paths: {e}")
            return {
                **state,
                "file_paths": []
            }
    
    def reason_about_context(self, state: QAState) -> QAState:
        """Perform logical reasoning about the retrieved context"""
        question = state["question"]
        context = state.get("context", "")
        retrieved_chunks = state.get("retrieved_chunks", [])
        
        if not context:
            return {
                **state,
                "reasoning_steps": ["No context retrieved - cannot reason"],
                "verification": {"confidence": "low", "reason": "No relevant context found"}
            }
        
        print(f"🧠 Reasoning about context...")
        
        try:
            # Analyze context and generate reasoning steps
            system_message = SystemMessage(
                content="""You are a logical reasoning system. Analyze the retrieved context and question,
then provide step-by-step reasoning about:
1. What information is available in the context
2. What information is missing
3. How the context relates to the question
4. What logical connections can be made
5. Any contradictions or uncertainties

Provide clear, numbered reasoning steps."""
            )
            
            # Limit context to 800 chars for reasoning (reduced from 2000)
            limited_context = context[:800] if len(context) > 800 else context
            
            user_message = HumanMessage(
                content=f"""Q: {question}

Context:
{limited_context}

Provide concise step-by-step reasoning."""
            )
            
            response = self.llm_client.invoke([system_message, user_message])
            reasoning_text = response.content if hasattr(response, 'content') else str(response)
            
            # Parse reasoning steps (split by numbers or bullets)
            reasoning_steps = []
            for line in reasoning_text.split('\n'):
                line = line.strip()
                if line and (line[0].isdigit() or line.startswith('-') or line.startswith('*')):
                    reasoning_steps.append(line)
            
            if not reasoning_steps:
                reasoning_steps = [reasoning_text[:200] + "..."]
            
            print(f"✅ Generated {len(reasoning_steps)} reasoning steps")
            
            return {
                **state,
                "reasoning_steps": reasoning_steps
            }
            
        except Exception as e:
            print(f"⚠️  Error in reasoning: {e}")
            return {
                **state,
                "reasoning_steps": [f"Reasoning error: {str(e)}"]
            }
    
    def generate_answer(self, state: QAState) -> QAState:
        """Generate grounded answer with reasoning steps (incorporates judge feedback during corrections)"""
        question = state["question"]
        context = state.get("context", "")
        retrieved_chunks = state.get("retrieved_chunks", [])
        reasoning_steps = state.get("reasoning_steps", [])
        short_term_memory = state.get("short_term_memory", [])
        correction_iteration = state.get("correction_iteration", 0)
        judge_evaluation = state.get("judge_evaluation", {})
        
        if not context:
            return {
                **state,
                "answer": "I couldn't find any relevant information to answer your question.",
                "error": "No context retrieved",
                "verification": {"confidence": "low", "reason": "No context available"}
            }
        
        if correction_iteration > 0:
            print(f"💬 Re-generating answer with correction guidance (iteration {correction_iteration})...")
        else:
            print(f"💬 Generating grounded answer with intelligent token allocation...")
        
        try:
            # Format memory for prompt
            short_memory_text = self._format_short_term_memory()
            
            # Build system message (include correction guidance if applicable)
            system_content = """Provide grounded answers from context. Reference sources (Source 1, 2, etc.), cite accurately, and note uncertainties."""
            
            # Add correction guidance if this is a correction iteration
            if correction_iteration > 0 and judge_evaluation.get("issues"):
                correction_guidance = "\n\n**CORRECTION NEEDED - Address these issues:**\n"
                for i, issue in enumerate(judge_evaluation.get("issues", [])[:3], 1):
                    correction_guidance += f"{i}. {issue.get('type', 'unknown')}: {issue.get('description', '')}\n"
                    if issue.get('suggestion'):
                        correction_guidance += f"   Suggestion: {issue['suggestion']}\n"
                
                if judge_evaluation.get("recommended_action"):
                    correction_guidance += f"\nAction: {judge_evaluation['recommended_action']}"
                
                system_content += correction_guidance
            
            # Get relevant long-term memory (already fetched in parallel_prep, or fetch now if missing)
            relevant_memory = state.get("relevant_memory", "")
            if not relevant_memory:
                # Fallback: fetch if not already done
                relevant_memory = self._summarize_relevant_memory(question, context)
            
            # Use intelligent token allocation
            allocated = self._allocate_token_budget(
                question=question,
                context=context,
                reasoning_steps=reasoning_steps,
                short_memory_text=short_memory_text,
                long_memory_text=relevant_memory,
                max_total_tokens=2500  # Leave 1500 for output
            )
            
            # Add memory to system message if available
            if allocated["long_memory"]:
                system_content += f"\n\nRelevant Memory: {allocated['long_memory']}"
            
            system_message = SystemMessage(content=system_content)
            
            # Build user message with allocated budget
            user_content_parts = []
            
            if allocated["reasoning"]:
                reasoning_text = " | ".join([str(r) for r in allocated["reasoning"]])
                user_content_parts.append(f"Reasoning: {reasoning_text}")
            
            if allocated["short_memory"]:
                user_content_parts.append(f"Previous: {allocated['short_memory']}")
            
            user_content_parts.extend([
                f"Context:\n{allocated['context']}",
                f"Q: {allocated['question']}",
                "Answer with source citations."
            ])
            
            user_message = HumanMessage(content="\n".join(user_content_parts))
            
            # Generate answer
            response = self.llm_client.invoke([system_message, user_message])
            answer = response.content if hasattr(response, 'content') else str(response)
            
            print(f"✅ Answer generated with intelligent token allocation")
            
            return {
                **state,
                "answer": answer
            }
            
        except Exception as e:
            error_msg = f"Error generating answer: {str(e)}"
            print(f"❌ {error_msg}")
            return {
                **state,
                "answer": f"I encountered an error while generating the answer: {str(e)}",
                "error": error_msg,
                "verification": {"confidence": "low", "reason": error_msg}
            }
    
    def verify_answer(self, state: QAState) -> QAState:
        """Verify answer and handle uncertainty"""
        question = state["question"]
        answer = state.get("answer", "")
        context = state.get("context", "")
        retrieved_chunks = state.get("retrieved_chunks", [])
        
        print(f"🔍 Verifying answer and checking uncertainty...")
        
        try:
            # Check if answer is grounded in context
            # Optimize verification prompt - limit context
            limited_context = context[:600] if len(context) > 600 else context
            limited_answer = answer[:400] if len(answer) > 400 else answer
            
            verification_prompt = f"""Verify answer:

Q: {question}
A: {limited_answer}
Context: {limited_context}

Evaluate: grounded? (yes/no/partial) | confidence (high/medium/low) | uncertainties | citations check
Format: yes|high|None|verified
Example: yes|high|None|verified"""
            
            messages = [HumanMessage(content=verification_prompt)]
            response = self.llm_client.invoke(messages)
            verification_text = response.content if hasattr(response, 'content') else str(response)
            
            # Parse verification
            parts = verification_text.split('|')
            grounded = parts[0].strip().lower() if len(parts) > 0 else "unknown"
            confidence = parts[1].strip().lower() if len(parts) > 1 else "medium"
            uncertainties = parts[2].strip() if len(parts) > 2 else "None"
            citations_check = parts[3].strip() if len(parts) > 3 else "Not verified"
            
            # Calculate confidence score based on retrieved chunks
            avg_score = sum(chunk["score"] for chunk in retrieved_chunks) / len(retrieved_chunks) if retrieved_chunks else 0
            
            verification = {
                "grounded": grounded,
                "confidence": confidence,
                "confidence_score": avg_score,
                "uncertainties": uncertainties,
                "citations_verified": citations_check,
                "num_sources": len(retrieved_chunks),
                "source_types": list(set(chunk["chunk_type"] for chunk in retrieved_chunks))
            }
            
            # Add uncertainty warning if needed
            if confidence == "low" or grounded == "no":
                answer = f"{answer}\n\n⚠️ Note: This answer has low confidence or may not be fully grounded in the available context."
            
            print(f"✅ Verification complete: {confidence} confidence, {grounded} grounded")
            
            return {
                **state,
                "answer": answer,
                "verification": verification
            }
            
        except Exception as e:
            print(f"⚠️  Error in verification: {e}")
            return {
                **state,
                "verification": {
                    "grounded": "unknown",
                    "confidence": "medium",
                    "error": str(e)
                }
            }
    
    def judge_answer(self, state: QAState) -> QAState:
        """Enhanced LLM judge with detailed, actionable feedback for correction"""
        question = state.get("question", "")
        answer = state.get("answer", "")
        context = state.get("context", "")
        reasoning_steps = state.get("reasoning_steps", [])
        verification = state.get("verification", {})
        correction_iteration = state.get("correction_iteration", 0)
        
        print(f"⚖️  LLM Judge evaluating answer (iteration {correction_iteration})...")
        
        try:
            # Enhanced judge prompt with detailed feedback structure
            limited_context = context[:800] if len(context) > 800 else context
            limited_reasoning = ' | '.join(reasoning_steps[:3]) if reasoning_steps else 'None'
            
            judge_prompt = f"""You are an expert judge evaluating a Q&A system's response. Provide detailed, actionable feedback.

**Question:** {question}

**Answer:** {answer}

**Available Context:** {limited_context}

**Reasoning:** {limited_reasoning}

**Verification:** Grounded: {verification.get('grounded', 'unknown')}, Confidence: {verification.get('confidence', 'unknown')}

Evaluate the answer and provide feedback in JSON format:
{{
    "score": 8.5,
    "verdict": "needs_improvement",  // good | needs_improvement | poor
    "strengths": ["accurate sources", "clear structure"],
    "issues": [
        {{
            "type": "missing_info",
            "description": "Missing specific exam dates",
            "suggestion": "Check context chunk [2] for date information"
        }}
    ],
    "correction_needed": true,
    "recommended_action": "Re-generate with focus on completeness and specific dates"
}}

**Evaluation Criteria:**
- **Accuracy**: Facts match context
- **Completeness**: All relevant info included
- **Grounding**: Claims supported by context
- **Clarity**: Well-structured and clear
- **Citations**: Proper source references

**Verdicts:**
- "good": Score ≥ 9.0, no issues
- "needs_improvement": Score 6-8.9, minor issues that can be fixed
- "poor": Score < 6, major issues or inaccuracies
"""
            
            messages = [HumanMessage(content=judge_prompt)]
            response = self.llm_client.invoke(messages)
            judge_text = response.content if hasattr(response, 'content') else str(response)
            
            # Parse JSON response
            try:
                # Extract JSON from response
                if "```json" in judge_text:
                    json_str = judge_text.split("```json")[1].split("```")[0].strip()
                elif "```" in judge_text:
                    json_str = judge_text.split("```")[1].split("```")[0].strip()
                else:
                    json_str = judge_text.strip()
                
                judge_eval = json.loads(json_str)
                
                # Ensure required fields
                if "verdict" not in judge_eval:
                    score = judge_eval.get("score", 7.0)
                    if score >= 9.0:
                        judge_eval["verdict"] = "good"
                    elif score >= 6.0:
                        judge_eval["verdict"] = "needs_improvement"
                    else:
                        judge_eval["verdict"] = "poor"
                
                if "correction_needed" not in judge_eval:
                    judge_eval["correction_needed"] = judge_eval["verdict"] in ["needs_improvement", "poor"]
                
            except json.JSONDecodeError:
                print(f"  ⚠️ Failed to parse judge JSON, using fallback")
                # Fallback: simple evaluation
                judge_eval = {
                    "score": 7.0,
                    "verdict": "approve" if "good" in judge_text.lower() or "excellent" in judge_text.lower() else "needs_improvement",
                    "strengths": [],
                    "issues": [],
                    "correction_needed": False,
                    "full_evaluation": judge_text
                }
            
            # Log judge decision
            verdict = judge_eval.get("verdict", "unknown")
            score = judge_eval.get("score", 0)
            
            if judge_eval.get("correction_needed") and correction_iteration < 2:
                print(f"  ⚠️  Verdict: {verdict} (score: {score}/10) - Correction recommended")
                if judge_eval.get("issues"):
                    print(f"     Issues identified: {len(judge_eval['issues'])}")
            else:
                print(f"  ✅ Verdict: {verdict} (score: {score}/10) - Approved")
            
            return {
                **state,
                "judge_evaluation": judge_eval
            }
            
        except Exception as e:
            print(f"⚠️  Error in judge evaluation: {e}")
            return {
                **state,
                "judge_evaluation": {
                    "score": 7.0,
                    "verdict": "good",
                    "correction_needed": False,
                    "error": str(e)
                }
            }
    
    def _should_correct_answer(self, state: QAState) -> str:
        """Decide if answer needs correction based on judge evaluation"""
        judge_eval = state.get("judge_evaluation", {})
        correction_iteration = state.get("correction_iteration", 0)
        
        # Max 2 total attempts (0=first, 1=second after 1st correction)
        if correction_iteration >= 2:
            print(f"  ℹ️  Max correction iterations reached, approving answer")
            return "approve"
        
        if judge_eval.get("correction_needed", False):
            return "correct"
        
        return "approve"
    
    def correct_answer(self, state: QAState) -> QAState:
        """Apply judge's correction feedback to improve the answer"""
        judge_eval = state.get("judge_evaluation", {})
        correction_iteration = state.get("correction_iteration", 0)
        correction_history = state.get("correction_history", [])
        
        print(f"🔧 Applying correction based on judge feedback...")
        
        # Record this correction attempt
        correction_record = {
            "iteration": correction_iteration,
            "judge_feedback": judge_eval,
            "previous_answer": state.get("answer", "")
        }
        correction_history.append(correction_record)
        
        # Log correction guidance
        if judge_eval.get("issues"):
            print(f"  Issues to address: {len(judge_eval['issues'])}")
            for i, issue in enumerate(judge_eval.get("issues", [])[:3], 1):
                print(f"    {i}. {issue.get('type', 'unknown')}: {issue.get('description', '')}")
        
        if judge_eval.get("recommended_action"):
            print(f"  Action: {judge_eval['recommended_action']}")
        
        # Update state for re-generation with correction guidance
        return {
            **state,
            "correction_iteration": correction_iteration + 1,
            "correction_history": correction_history,
            # Keep existing retrieval context, reasoning - only re-generate answer
            # The generate_answer method will see judge_evaluation and adjust accordingly
        }
    
    def update_memory(self, state: QAState) -> QAState:
        """Update short-term and long-term memory"""
        question = state["question"]
        answer = state["answer"]
        sources = state.get("sources", [])
        
        # Add to short-term memory
        turn: ConversationTurn = {
            "question": question,
            "answer": answer,
            "timestamp": datetime.now().isoformat(),
            "sources": sources
        }
        self.short_term_memory.append(turn)
        
        # Update long-term memory immediately for real-time sync with dashboard
        self._update_long_term_memory()
        
        return {
            **state,
            "short_term_memory": list(self.short_term_memory)
        }
    
    def ask(self, question: str, reformulate_cached: bool = True) -> Dict[str, Any]:
        """
        Ask a question and get an answer with memory, reasoning, and verification
        
        Args:
            question: The question to ask
            reformulate_cached: If True, reformulate cached answers with current context.
                              If False, return cached answer directly (faster).
        """
        # Check cache first
        cache_hit = self._check_qa_cache(question)
        
        if cache_hit:
            # Cache hit!
            if not reformulate_cached:
                # Return cached answer directly (fastest)
                return {
                    "question": question,
                    "answer": cache_hit["answer"],
                    "reasoning_steps": [],
                    "verification": {"confidence": "high", "reason": "Cached result"},
                    "sources": cache_hit["sources"],
                    "file_paths": [],
                    "retrieval_score": {"total": 0, "breakdown": {}, "note": "cached"},
                    "judge_evaluation": {},
                    "retrieval_component_verified": True,
                    "num_chunks": len(cache_hit.get("retrieved_chunks", [])),
                    "error": None,
                    "cache_hit": True,
                    "cache_reformulated": False,
                    "cache_similarity": cache_hit["similarity"],
                    "memory_used": {
                        "short_term_turns": len(self.short_term_memory),
                        "long_term_db": self.long_term_memory_db
                    }
                }
            else:
                # Reformulate with cached context (skip retrieval, faster than full pipeline)
                print(f"🔄 Reformulating cached answer with current context...")
                
                # Build minimal state with cached retrieval data
                reformulation_state: QAState = {
                    "question": question,
                    "retrieved_chunks": cache_hit.get("retrieved_chunks", []),
                    "context": cache_hit.get("retrieval_context", ""),
                    "reasoning_steps": [],
                    "answer": "",
                    "verification": {},
                    "sources": cache_hit["sources"],
                    "file_paths": [],
                    "relevant_memory": "",
                    "retrieval_score": {"total": 0, "breakdown": {}, "note": "reformulated_from_cache"},
                    "judge_evaluation": {},
                    "retrieval_component_verified": True,
                    "short_term_memory": list(self.short_term_memory),
                    "error": None
                }
                
                # Only run answer generation (skip retrieval and reasoning)
                reformulation_state = self.generate_answer(reformulation_state)
                reformulation_state = self.verify_answer(reformulation_state)
                reformulation_state = self.update_memory(reformulation_state)
                
                return {
                    "question": reformulation_state["question"],
                    "answer": reformulation_state["answer"],
                    "reasoning_steps": reformulation_state.get("reasoning_steps", []),
                    "verification": reformulation_state.get("verification", {}),
                    "sources": reformulation_state.get("sources", []),
                    "file_paths": reformulation_state.get("file_paths", []),
                    "retrieval_score": reformulation_state.get("retrieval_score", {}),
                    "judge_evaluation": reformulation_state.get("judge_evaluation", {}),
                    "retrieval_component_verified": True,
                    "num_chunks": len(cache_hit.get("retrieved_chunks", [])),
                    "error": reformulation_state.get("error"),
                    "cache_hit": True,
                    "cache_reformulated": True,
                    "cache_similarity": cache_hit["similarity"],
                    "memory_used": {
                        "short_term_turns": len(reformulation_state.get("short_term_memory", [])),
                        "long_term_db": self.long_term_memory_db
                    }
                }
        
        # Cache miss - run full pipeline
        initial_state: QAState = {
            "question": question,
            "original_question": question,  # Will be set by understand_query node
            "reformulated_queries": [],
            "query_intent": "unknown",
            "retrieved_chunks": [],
            "context": "",
            "reasoning_steps": [],
            "answer": "",
            "verification": {},
            "sources": [],
            "file_paths": [],
            "relevant_memory": "",
            "retrieval_score": {"total": 0, "breakdown": {}},
            "judge_evaluation": {},
            "correction_iteration": 0,
            "correction_history": [],
            "retrieval_component_verified": False,
            "short_term_memory": list(self.short_term_memory),
            "error": None
        }
        
        # Run the graph
        final_state = self.graph.invoke(initial_state)
        
        # Store in cache for future use (use ORIGINAL question, not reformulated)
        self._store_in_qa_cache(
            question=question,  # Use original question for cache matching
            answer=final_state["answer"],
            sources=final_state.get("sources", []),
            retrieval_context=final_state.get("context", ""),
            retrieved_chunks=final_state.get("retrieved_chunks", [])
        )
        
        return {
            "question": question,  # Return original question
            "reformulated_question": final_state.get("question"),  # Show reformulated version
            "query_intent": final_state.get("query_intent", "unknown"),
            "answer": final_state["answer"],
            "reasoning_steps": final_state.get("reasoning_steps", []),
            "verification": final_state.get("verification", {}),
            "sources": final_state.get("sources", []),
            "file_paths": final_state.get("file_paths", []),
            "retrieval_score": final_state.get("retrieval_score", {"total": 0, "breakdown": {}}),
            "judge_evaluation": final_state.get("judge_evaluation", {}),
            "retrieval_component_verified": final_state.get("retrieval_component_verified", False),
            "num_chunks": len(final_state.get("retrieved_chunks", [])),
            "error": final_state.get("error"),
            "cache_hit": False,
            "cache_reformulated": False,
            "cache_similarity": 0.0,
            "memory_used": {
                "short_term_turns": len(final_state.get("short_term_memory", [])),
                "long_term_db": self.long_term_memory_db
            }
        }
    
    def clear_memory(self):
        """Clear all memory"""
        self.short_term_memory.clear()
        try:
            conn = sqlite3.connect(self.long_term_memory_db)
            cursor = conn.cursor()
            cursor.execute("DELETE FROM conversations")
            cursor.execute("DELETE FROM memory_summaries")
            conn.commit()
            conn.close()
            print("🧹 Memory cleared (short-term and long-term database)")
        except Exception as e:
            print(f"⚠️  Error clearing long-term memory: {e}")
            print("🧹 Short-term memory cleared")
    
    def ask_with_filters(
        self, 
        question: str, 
        file_type: Optional[str] = None,
        file_name: Optional[str] = None
    ) -> Dict[str, Any]:
        """Ask a question with optional filters"""
        question_text = question
        print(f"🔍 Retrieving relevant chunks for: {question_text[:100]}...")
        
        try:
            # Embed the question
            query_embedding = self._embed_query(question_text)
            
            # Build filter if needed
            query_filter = None
            if file_type or file_name:
                conditions = []
                if file_type:
                    conditions.append(
                        FieldCondition(key="chunk_type", match=MatchValue(value=file_type))
                    )
                if file_name:
                    conditions.append(
                        FieldCondition(key="file_name", match=MatchValue(value=file_name))
                    )
                
                if len(conditions) == 1:
                    query_filter = Filter(must=[conditions[0]])
                elif len(conditions) > 1:
                    query_filter = Filter(must=conditions)
            
            # Search Qdrant
            search_results = self.qdrant_client.query_points(
                collection_name=self.collection_name,
                query=query_embedding,
                query_filter=query_filter,
                limit=self.top_k,
                with_payload=True
            )
            
            # Extract chunks
            retrieved_chunks = []
            for point in search_results.points:
                payload = point.payload
                chunk_data = {
                    "chunk_id": payload.get("chunk_id"),
                    "file_name": payload.get("file_name"),
                    "file_path": payload.get("file_path"),
                    "chunk_type": payload.get("chunk_type"),
                    "content": payload.get("content", ""),
                    "description": payload.get("description", ""),
                    "score": point.score
                }
                retrieved_chunks.append(chunk_data)
            
            # Build context
            context_parts = []
            for idx, chunk in enumerate(retrieved_chunks, 1):
                context_parts.append(
                    f"[Source {idx}] File: {chunk['file_name']} ({chunk['chunk_type']})\n"
                    f"Description: {chunk['description']}\n"
                    f"Content: {chunk['content'][:500]}...\n"
                )
            
            context = "\n---\n".join(context_parts)
            
            # Generate answer
            system_message = SystemMessage(
                content="You are a helpful assistant that answers questions based on the provided context."
            )
            
            user_message = HumanMessage(
                content=f"""Based on the following context, please answer the question.

Context:
{context}

Question: {question_text}

Please provide a clear and accurate answer based on the context."""
            )
            
            response = self.llm_client.invoke([system_message, user_message])
            answer = response.content if hasattr(response, 'content') else str(response)
            
            sources = []
            for chunk in retrieved_chunks:
                resolved = self._resolve_data_cleaned_path(chunk.get("file_name", ""), chunk.get("file_path", ""))
                sources.append({
                    "file_name": chunk["file_name"],
                    "file_path": chunk["file_path"],
                    "chunk_type": chunk["chunk_type"],
                    "score": chunk["score"],
                    "data_cleaned_path": resolved,
                })
            return {
                "question": question_text,
                "answer": answer,
                "sources": sources,
                "num_chunks": len(retrieved_chunks)
            }
            
        except Exception as e:
            return {
                "question": question_text,
                "answer": f"I encountered an error: {str(e)}",
                "sources": [],
                "num_chunks": 0,
                "error": str(e)
            }


def interactive_qa():
    """Interactive Q&A interface"""
    print("🚀 Initializing Retrieval Q&A Agent...\n")
    
    agent = RetrievalQAAgent(
        lm_studio_url="http://localhost:1234/v1",
        llm_model="qwen/qwen3-vl-4b",
        embedding_model="text-embedding-qwen3-embedding-4b",
        qdrant_host="localhost",
        qdrant_port=6333,
        collection_name="medtech_chunks",
        top_k=3  # Optimized for 4096 token context limit
    )
    
    print("\n" + "="*60)
    print("📚 Retrieval Q&A Agent with Memory Ready!")
    print("="*60)
    print("Ask questions about your documents.")
    print("Commands: 'quit'/'exit' to stop, 'clear' to clear memory, 'memory' to show memory status")
    print()
    
    while True:
        try:
            question = input("❓ Your question: ").strip()
            
            if question.lower() in ['quit', 'exit', 'q']:
                print("\n👋 Goodbye!")
                break
            
            if question.lower() == 'clear':
                agent.clear_memory()
                print("✅ Memory cleared\n")
                continue
            
            if question.lower() == 'memory':
                print(f"\n🧠 Memory Status:")
                print(f"  Short-term: {len(agent.short_term_memory)} turns")
                # Get count from database
                try:
                    conn = sqlite3.connect(agent.long_term_memory_db)
                    cursor = conn.cursor()
                    cursor.execute("SELECT COUNT(*) FROM conversations")
                    count = cursor.fetchone()[0]
                    conn.close()
                    print(f"  Long-term: {count} conversations stored in {agent.long_term_memory_db}")
                except:
                    print(f"  Long-term: Database at {agent.long_term_memory_db}")
                print()
                continue
            
            if not question:
                continue
            
            print("\n" + "-"*60)
            result = agent.ask(question)
            
            # Show cache status
            if result.get("cache_hit"):
                if result.get("cache_reformulated"):
                    print(f"\n💾 Cache Hit (Reformulated) - Similarity: {result.get('cache_similarity', 0):.4f}")
                    print(f"   ⚡ Skipped retrieval, reformulated with current context")
                else:
                    print(f"\n💾 Cache Hit (Direct) - Similarity: {result.get('cache_similarity', 0):.4f}")
                    print(f"   ⚡ Instant response from cache")
            else:
                print(f"\n🔍 Cache Miss - Running full pipeline and caching result")
            
            # Show query reformulation
            if result.get("reformulated_question") and result.get("reformulated_question") != question:
                print(f"\n🔍 Query Understanding:")
                print(f"   Original: {question}")
                print(f"   Reformulated: {result.get('reformulated_question')}")
                if result.get("query_intent") != "unknown":
                    print(f"   Intent: {result.get('query_intent')}")
            
            print(f"\n💡 Answer:")
            print(result["answer"])
            
            if result.get("retrieval_score"):
                score = result["retrieval_score"]
                if score.get("note") != "cached" and score.get("note") != "reformulated_from_cache":
                    print(f"\n📊 Retrieval Quality Score: {score.get('total', 0)}/15 ({score.get('percentage', 0)}%)")
                    if score.get('breakdown'):
                        print(f"   Breakdown:")
                        for category, points in score.get('breakdown', {}).items():
                            print(f"     - {category.replace('_', ' ').title()}: {points}/3")
            
            if result.get("retrieval_component_verified"):
                print(f"\n✅ Retrieval Component: Verified (using semantic search with Qdrant)")
            
            if result.get("file_paths"):
                print(f"\n📁 Local File Paths ({len(result['file_paths'])} files):")
                for idx, path in enumerate(result["file_paths"][:5], 1):  # Show first 5
                    print(f"  {idx}. {path}")
                if len(result["file_paths"]) > 5:
                    print(f"  ... and {len(result['file_paths']) - 5} more")
            
            if result.get("reasoning_steps"):
                print(f"\n🧠 Reasoning Steps:")
                for step in result["reasoning_steps"][:5]:  # Show first 5 steps
                    print(f"  • {step}")
            
            if result.get("judge_evaluation"):
                judge = result["judge_evaluation"]
                print(f"\n⚖️  Judge Evaluation:")
                print(f"  - Overall Quality: {judge.get('overall_quality', 'unknown')}")
                print(f"  - Accuracy: {judge.get('accuracy', 'unknown')}")
                print(f"  - Grounding: {judge.get('grounding', 'unknown')}")
                print(f"  - Recommendation: {judge.get('recommendation', 'unknown')}")
            
            if result.get("verification"):
                verif = result["verification"]
                print(f"\n✅ Verification:")
                print(f"  - Grounded: {verif.get('grounded', 'unknown')}")
                print(f"  - Confidence: {verif.get('confidence', 'medium')} (score: {verif.get('confidence_score', 0):.4f})")
                if verif.get('uncertainties') and verif.get('uncertainties') != "None":
                    print(f"  - Uncertainties: {verif.get('uncertainties')}")
                if verif.get('source_types'):
                    print(f"  - Source types: {', '.join(verif.get('source_types', []))}")
            
            if result["sources"]:
                print(f"\n📄 Sources ({result['num_chunks']} chunks):")
                for idx, source in enumerate(result["sources"], 1):
                    line = f"  {idx}. {source['file_name']} ({source['chunk_type']}) - Score: {source['score']:.4f}"
                    if source.get("data_cleaned_path"):
                        line += f"\n      → {source['data_cleaned_path']}"
                    print(line)
            
            if result.get("memory_used"):
                mem = result["memory_used"]
                print(f"\n🧠 Memory: {mem['short_term_turns']} recent turns, long-term stored in {mem.get('long_term_db', 'database')}")
            
            if result.get("error"):
                print(f"\n⚠️  Error: {result['error']}")
            
            print("\n" + "-"*60 + "\n")
            
        except KeyboardInterrupt:
            print("\n\n👋 Goodbye!")
            break
        except Exception as e:
            print(f"\n❌ Error: {e}\n")


if __name__ == "__main__":
    interactive_qa()

