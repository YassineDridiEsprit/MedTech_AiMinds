# Retrieval Q&A Agent - System Architecture

## System Overview

The Retrieval Q&A Agent is a sophisticated RAG (Retrieval-Augmented Generation) system that combines vector search, semantic retrieval, reasoning, and memory management to provide accurate, grounded answers to user questions.

```mermaid
graph TB
    User[👤 User] --> Agent[Retrieval QA Agent]
    Agent --> LLM[🤖 LM Studio<br/>LLM & Embeddings]
    Agent --> Qdrant[📦 Qdrant<br/>Vector Database]
    Agent --> SQLite[💾 SQLite<br/>Memory & Cache]
    
    style Agent fill:#4CAF50,color:#fff
    style LLM fill:#2196F3,color:#fff
    style Qdrant fill:#FF9800,color:#fff
    style SQLite fill:#9C27B0,color:#fff
```

**Core Components:**
- **Retrieval QA Agent** - Main orchestrator with LangGraph workflow
- **LM Studio** - LLM inference and text embeddings
- **Qdrant** - Vector similarity search for document chunks
- **SQLite** - Long-term memory, conversation history, Q&A cache

---

## High-Level Architecture

```mermaid
graph LR
    subgraph "Data Ingestion Pipeline"
        Files[📁 Files<br/>PDF, Images, Audio] --> Detection[Data Detection Agent]
        Detection --> Processing[Processing<br/>VLM, OCR, Whisper]
        Processing --> Chunks[Chunked Data]
        Chunks --> Qdrant1[Qdrant Storage]
    end
    
    subgraph "Query Pipeline"
        Query[❓ User Query] --> QA[Retrieval QA Agent]
        QA --> Retrieval[Vector Retrieval]
        Retrieval --> Qdrant2[Qdrant Search]
        Qdrant2 --> Context[Retrieved Context]
        Context --> LLM1[LLM Generation]
        LLM1 --> Answer[📝 Answer]
    end
    
    subgraph "Memory System"
        Answer --> Memory[Memory Management]
        Memory --> STM[Short-Term<br/>Recent Turns]
        Memory --> LTM[Long-Term<br/>SQLite DB]
        Memory --> Cache[Q&A Cache<br/>SQLite]
    end
    
    style QA fill:#4CAF50,color:#fff
    style LLM1 fill:#2196F3,color:#fff
    style Qdrant1 fill:#FF9800,color:#fff
    style Qdrant2 fill:#FF9800,color:#fff
    style Memory fill:#9C27B0,color:#fff
```

---

## Component Architecture

### 1. Retrieval QA Agent

The central orchestrator managing the entire Q&A workflow using LangGraph.

**Key Responsibilities:**
- Query understanding and reformulation
- Vector retrieval from Qdrant
- Context reasoning and answer generation
- Answer verification and judging
- Memory management (short-term and long-term)
- Q&A caching for performance

**Technologies:**
- Python 3.x
- LangGraph for workflow orchestration
- LangChain for LLM integration

---

### 2. LangGraph Workflow

```mermaid
graph TD
    Start([START]) --> Understand[🔍 Understand Query<br/>Intent Analysis<br/>Query Reformulation]
    Understand --> Retrieve[📚 Retrieve Chunks<br/>Qdrant Search<br/>Multi-modal Support]
    Retrieve --> VerifyRetrieval[✅ Verify Retrieval<br/>Component Check]
    VerifyRetrieval --> ParallelPrep[⚡ Parallel Preparation]
    
    ParallelPrep --> GetPaths[📂 Get File Paths]
    ParallelPrep --> GetMemory[🧠 Get Memory]
    
    GetPaths --> Score[📊 Calculate Score<br/>Retrieval Quality]
    GetMemory --> Score
    
    Score --> Reason[💭 Reason About Context<br/>Logical Analysis]
    Reason --> Generate[✍️ Generate Answer<br/>Token Budget Allocation]
    Generate --> Verify[🔍 Verify Answer<br/>Grounding Check]
    Verify --> Judge[⚖️ Judge Answer<br/>Quality Evaluation]
    
    Judge --> Decision{Needs<br/>Correction?}
    Decision -->|Yes<br/>Score < 9.0<br/>Iteration < 2| Correct[🔧 Correct Answer<br/>Apply Feedback]
    Decision -->|No<br/>Score ≥ 9.0<br/>or Max Iterations| UpdateMem[💾 Update Memory<br/>Short + Long Term]
    
    Correct --> Generate
    UpdateMem --> End([END])
    
    style Understand fill:#E3F2FD
    style Retrieve fill:#FFF3E0
    style Generate fill:#E8F5E9
    style Judge fill:#FCE4EC
    style Correct fill:#FFF9C4
    style UpdateMem fill:#F3E5F5
```

**Workflow Nodes:**

1. **understand_query** - Analyzes intent, reformulates for better retrieval
2. **retrieve** - Searches Qdrant for relevant chunks
3. **verify_retrieval** - Ensures correct retrieval component used
4. **parallel_prep** - Fetches file paths and memory in parallel
5. **calculate_score** - Evaluates retrieval quality (0-15 points)
6. **reason** - Performs logical reasoning about context
7. **generate_answer** - Creates grounded answer with token optimization
8. **verify_answer** - Checks grounding and confidence
9. **judge_answer** - Evaluates quality with detailed feedback
10. **correct_answer** - Applies corrections based on judge feedback (if needed)
11. **update_memory** - Saves conversation to memory and cache

---

### 3. Data Flow Diagram

```mermaid
sequenceDiagram
    participant U as User
    participant A as Agent
    participant C as Cache (SQLite)
    participant Q as Qdrant
    participant L as LM Studio
    participant M as Memory (SQLite)
    
    U->>A: Ask Question
    A->>C: Check Q&A Cache
    
    alt Cache Hit
        C-->>A: Return Cached Answer
        A-->>U: Instant Response
    else Cache Miss
        A->>L: Reformulate Query
        L-->>A: Optimized Query
        
        A->>L: Embed Query
        L-->>A: Query Embedding
        
        A->>Q: Search Similar Chunks
        Q-->>A: Retrieved Chunks
        
        par Parallel Operations
            A->>A: Get File Paths
            A->>M: Get Relevant Memory
        end
        
        A->>L: Reason About Context
        L-->>A: Reasoning Steps
        
        A->>L: Generate Answer
        L-->>A: Generated Answer
        
        A->>L: Verify Answer
        L-->>A: Verification Result
        
        A->>L: Judge Answer
        L-->>A: Judge Evaluation
        
        alt Needs Correction
            A->>L: Re-generate with Feedback
            L-->>A: Corrected Answer
            A->>L: Judge Again
            L-->>A: Final Evaluation
        end
        
        A->>M: Save to Memory
        A->>C: Cache Q&A Pair
        A-->>U: Final Answer
    end
```

---

## Database Schemas

### SQLite Database Structure

**Database:** `long_term_memory.db`

#### Table 1: conversations

```sql
CREATE TABLE conversations (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    question TEXT NOT NULL,
    answer TEXT NOT NULL,
    sources TEXT,              -- JSON array of sources
    timestamp TEXT NOT NULL,
    topics TEXT,               -- Comma-separated keywords
    summary TEXT,              -- Brief summary
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

CREATE INDEX idx_conversations_timestamp ON conversations(timestamp);
CREATE INDEX idx_conversations_topics ON conversations(topics);
```

#### Table 2: memory_summaries

```sql
CREATE TABLE memory_summaries (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    period TEXT NOT NULL,      -- e.g., "2024-01-01 to 2024-01-07"
    summary TEXT NOT NULL,
    topics TEXT,
    num_conversations INTEGER,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);
```

#### Table 3: qa_cache

```sql
CREATE TABLE qa_cache (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    question TEXT NOT NULL,
    question_embedding BLOB NOT NULL,     -- Serialized numpy array
    answer TEXT NOT NULL,
    sources TEXT,                          -- JSON array
    retrieval_context TEXT,
    retrieved_chunks TEXT,                 -- JSON array
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    last_accessed TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    access_count INTEGER DEFAULT 0
);

CREATE INDEX idx_qa_cache_question ON qa_cache(question);
CREATE INDEX idx_qa_cache_access ON qa_cache(last_accessed DESC);
```

**Caching Strategy:**
- Stores question embeddings for similarity matching
- Cosine similarity threshold: 0.95
- Tracks access frequency for cache management

---

### Qdrant Vector Database

**Collection:** `medtech_chunks`

**Vector Configuration:**
- Dimensions: 2560 (embedding model dependent)
- Distance Metric: Cosine similarity
- Indexing: HNSW (Hierarchical Navigable Small World)

**Payload Structure:**
```python
{
    "chunk_id": "unique-id",
    "content": "chunk text content",
    "description": "detailed description from VLM/OCR",
    "chunk_type": "pdf_page | image | audio_text",
    "file_name": "original_file.pdf",
    "file_path": "data_cleaned/category/type/file.json",
    "page_number": 1,              # For PDFs
    "metadata": {
        "category": "study",
        "subcategory": "computer_science",
        "processed_date": "2026-01-15"
    }
}
```

---

## State Management

### QAState TypedDict

```python
{
    "question": str,                      # Current working question
    "original_question": str,             # User's raw input
    "reformulated_queries": List[str],    # Alternative phrasings
    "query_intent": str,                  # factual_lookup, comparison, etc.
    
    "retrieved_chunks": List[Dict],       # Qdrant results
    "context": str,                       # Formatted context for LLM
    "reasoning_steps": List[str],         # Logical reasoning
    "answer": str,                        # Generated answer
    
    "verification": Dict,                 # Grounding and confidence
    "sources": List[Dict],                # Source citations
    "file_paths": List[str],              # Local file paths
    
    "relevant_memory": str,               # Long-term memory summary
    "retrieval_score": Dict,              # Quality metrics (0-15)
    "judge_evaluation": Dict,             # Judge feedback with issues
    
    "correction_iteration": int,          # Correction attempt count
    "correction_history": List[Dict],     # History of corrections
    
    "retrieval_component_verified": bool,
    "short_term_memory": List[Dict],      # Recent turns
    "error": Optional[str]
}
```

---

## Integration Points

### 1. LM Studio Integration

```mermaid
graph LR
    Agent[Agent] -->|HTTP POST| LLM[LM Studio API<br/>localhost:1234/v1]
    
    subgraph "LM Studio Services"
        LLM --> Chat[/v1/chat/completions<br/>LLM Inference]
        LLM --> Embed[/v1/embeddings<br/>Text Embeddings]
    end
    
    Chat -->|JSON Response| Agent
    Embed -->|Embedding Vector| Agent
    
    style LLM fill:#2196F3,color:#fff
```

**Endpoints Used:**
- `POST /v1/chat/completions` - LLM text generation
- `POST /v1/embeddings` - Query and text embedding

**Models:**
- LLM: `qwen/qwen3-vl-4b` (configurable)
- Embeddings: `text-embedding-qwen3-embedding-4b`

### 2. Qdrant Integration

```python
# Connection
QdrantClient(host="localhost", port=6333)

# Search Operation
client.search(
    collection_name="medtech_chunks",
    query_vector=embedding,
    limit=3,
    with_payload=True,
    score_threshold=0.3
)
```

---

## Memory Management

```mermaid
graph TB
    subgraph "Short-Term Memory"
        STM[Deque<br/>Max 5 Turns]
        STM --> T1[Turn 1]
        STM --> T2[Turn 2]
        STM --> T3[Turn 3]
    end
    
    subgraph "Long-Term Memory"
        LTM[SQLite Database]
        LTM --> Conv[Conversations Table<br/>All History]
        LTM --> Summary[Summaries Table<br/>Periodic Summaries]
    end
    
    subgraph "Q&A Cache"
        Cache[SQLite Cache Table]
        Cache --> Embed[Question Embeddings]
        Cache --> Answers[Cached Answers]
    end
    
    STM -->|Every 3 Turns| Summarize[Summarize & Store]
    Summarize --> LTM
    
    Answer[Generated Answer] --> Cache
    Answer --> STM
    
    style STM fill:#4CAF50,color:#fff
    style LTM fill:#2196F3,color:#fff
    style Cache fill:#FF9800,color:#fff
```

**Memory Tiers:**
1. **Short-Term** - Last 5 conversation turns (in-memory deque)
2. **Long-Term** - All conversations in SQLite, periodically summarized
3. **Cache** - Q&A pairs with embeddings for instant retrieval

**Progressive Summarization:**
- Recent turns: Full detail
- Older turns: Progressively summarized
- Ancient history: High-level summaries

---

## Token Budget Allocation

```mermaid
pie title Token Budget Distribution (4096 total)
    "Question" : 200
    "Retrieval Context (60%)" : 1500
    "Short-Term Memory (25%)" : 625
    "Long-Term Memory (15%)" : 375
    "Output Reserve" : 1396
```

**Priority Order:**
1. Question (required, ~200 tokens)
2. Retrieval context (60% of budget)
3. Short-term memory (25% of budget)
4. Long-term memory summary (15% of budget)
5. Output space (~1500 tokens reserved)

**Dynamic Allocation:**
- If retrieval context is small, give more to memory
- Progressive truncation only when exceeding budget
- Full descriptions prioritized over hardcoded limits

---

## Performance Optimizations

### 1. Q&A Caching

**Benefits:**
- Cache hits: ~0ms response time
- Cache reformulation: ~1-2s (80% faster than full pipeline)
- Reduces LLM and Qdrant load

**Strategy:**
- Embed questions and store in SQLite
- Cosine similarity matching (threshold: 0.95)
- Two modes: direct return or reformulation

### 2. Parallel Operations

**Parallel Preparation Node:**
```python
# Runs simultaneously
- get_file_paths()  # Resolve Qdrant paths to local files
- get_memory()      # Fetch relevant long-term memory
```

### 3. Intelligent Iteration

**Correction Loop:**
- Only triggers when judge score < 9.0
- Max 2 total attempts
- Targeted re-generation with specific feedback
- Expected frequency: ~20-30% of queries

---

## Error Handling

**Graceful Degradation:**
- Qdrant unavailable → Fallback to error message
- LLM timeout → Retry with exponential backoff
- Empty retrieval → Clear explanation to user
- Judge failure → Default to approval

**Error State:**
```python
{
    "error": "description",
    "fallback_used": True,
    "partial_results": {...}
}
```

---

## Configuration

**Agent Initialization:**
```python
RetrievalQAAgent(
    lm_studio_url="http://localhost:1234/v1",
    llm_model="qwen/qwen3-vl-4b",
    embedding_model="text-embedding-qwen3-embedding-4b",
    qdrant_host="localhost",
    qdrant_port=6333,
    collection_name="medtech_chunks",
    top_k=3,                          # Number of chunks to retrieve
    short_term_memory_size=5,         # Recent turns to keep
    long_term_memory_db="long_term_memory.db"
)
```

---

## API Interface

**Main Method:**
```python
result = agent.ask(
    question="Your question here",
    reformulate_cached=True  # Use cache reformulation
)
```

**Response Format:**
```python
{
    "question": "original question",
    "reformulated_question": "optimized query",
    "query_intent": "factual_lookup",
    "answer": "generated answer",
    "reasoning_steps": [...],
    "verification": {...},
    "sources": [...],
    "file_paths": [...],
    "retrieval_score": {"total": 12.5, "breakdown": {...}},
    "judge_evaluation": {"score": 9.2, "verdict": "good", ...},
    "num_chunks": 3,
    "cache_hit": False,
    "memory_used": {...}
}
```

---

## Deployment Architecture

```mermaid
graph TB
    subgraph "User Layer"
        CLI[Command Line Interface]
        API[REST API<br/>Future]
    end
    
    subgraph "Application Layer"
        Agent[Retrieval QA Agent<br/>Python Application]
    end
    
    subgraph "Service Layer"
        LLM[LM Studio<br/>localhost:1234]
        Qdrant[Qdrant Server<br/>localhost:6333]
    end
    
    subgraph "Data Layer"
        SQLite[SQLite DB<br/>local file]
        Files[Data Cleaned<br/>JSON files]
    end
    
    CLI --> Agent
    API -.-> Agent
    Agent --> LLM
    Agent --> Qdrant
    Agent --> SQLite
    Agent --> Files
    
    style Agent fill:#4CAF50,color:#fff
    style LLM fill:#2196F3,color:#fff
    style Qdrant fill:#FF9800,color:#fff
    style SQLite fill:#9C27B0,color:#fff
```

---

## Future Enhancements

**Planned Features:**
- Multi-query retrieval using alternative phrasings
- Cache warming with common questions
- Advanced rate limiting and security
- REST API for web applications
- Streaming responses for long answers
- Multi-modal answer generation (text + images)
- Fine-tuned retrieval scoring model
