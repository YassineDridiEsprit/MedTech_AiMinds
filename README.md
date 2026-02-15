# MedTech AiMinds - Intelligent Memory & RAG Pipeline

MedTech AiMinds is a sophisticated personal growth and memory management platform. It utilizes a state-of-the-art RAG (Retrieval-Augmented Generation) pipeline to process diverse data types (images, PDFs, audio) and provide an interactive, context-aware interface for self-reflection and knowledge retrieval.

## 🌟 Key Features

### 🧠 Intelligent Ingestion
- **Multi-modal Support**: Automatically processes Images (VLM), PDFs (OCR/Parsing), and Audio (Whisper).
- **Dynamic Organization**: Classifies documents into categories (Study, Work, Health, etc.) and domains.
- **Smart Chunking**: Implements bidirectional linking between chunks for context-aware retrieval.

### 🔍 Advanced RAG Pipeline
- **Vector Search**: High-performance similarity search using Qdrant.
- **Reasoning Engine**: Step-by-step logical analysis of retrieved context before answering.
- **Dual Memory**: Combines short-term conversation context with long-term SQLite-based memory summaries.
- **Grounded Verification**: Answers are cross-checked against sources with confidence scoring.

### 🎨 Immersive Interface
- **Memory Constellation**: A 3D-inspired visual explorer of your thoughts and documents.
- **Personal Evolution**: Track your growth through conversation history and topic trends.
- **Integrated Dashboard**: Quick access to recent reflections and a "Memory Spotlight".

---

## 🏗️ System Architecture

For a deep dive into the technical details, see [ARCHITECTURE.md](ARCHITECTURE.md).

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

---

## 🛠️ Tech Stack

- **Backend**: Python 3.8+, Django (Frontend Server)
- **AI Orchestration**: LangGraph, LangChain
- **Vector Database**: Qdrant
- **Persistent Storage**: SQLite (Long-term memory & Q&A cache)
- **Models**:
  - LLM/VLM: `qwen3-vl-4b` via LM Studio
  - Embeddings: `qwen3-embedding-4b` via LM Studio
  - Transcription: OpenAI Whisper

---

## 🚀 Getting Started

### Prerequisites

1.  **LM Studio**: Run the local server (default: `http://localhost:1234`) with supported models.
2.  **Qdrant**: Run via Docker: `docker run -p 6333:6333 qdrant/qdrant:latest`

### Installation

1.  **Clone the repository**:
    ```bash
    git clone https://github.com/YassineDridiEsprit/MedTech_AiMinds.git
    cd MedTech_AiMinds
    ```

2.  **Set up virtual environment**:
    ```bash
    python -m venv myenv
    myenv\Scripts\activate  # Windows
    source myenv/bin/activate  # Linux/Mac
    ```

3.  **Install dependencies**:
    ```bash
    pip install -r requirements.txt
    ```

---

## 📖 Usage

### 1. Data Ingestion
Place your raw files in the `data/` folder and run the ingestion agent:
```bash
python agents/data_detection_agent.py
```
This will organize files into `data_cleaned/` and populate Qdrant.

### 2. Retrieval & Q&A
Run the interactive Q&A agent:
```bash
python agents/retrieval_qa_agent.py
```

### 3. Web Interface
Start the Django development server:
```bash
cd Frontend
python manage.py runserver
```

---

## 📁 Project Structure

```text
MedTechHack/
├── agents/                  # AI Intelligence Layer
│   ├── data_detection_agent.py    # Ingestion & Multi-modal processing
│   ├── retrieval_qa_agent.py      # RAG & Reasoning engine
│   └── agent_api.py               # Flask API wrapper for agents
├── Frontend/                # User Interface Layer (Django)
│   ├── core/                      # Application logic & views
│   ├── hackathon_project/         # Django settings & config
│   ├── static/                    # CSS, JS, and Images
│   └── templates/                 # HTML templates
├── data/                    # Raw input folder (Drop files here)
├── data_cleaned/            # Processed & organized output
├── ARCHITECTURE.md          # Deep technical documentation
├── long_term_memory.db      # SQLite persistent memory
├── .gitignore               # Root-level exclusions
├── requirements.txt         # Project dependencies
└── README.md                # This master documentation
```

---

## 📝 License

Distributed under the MIT License. See `LICENSE` for more information.
