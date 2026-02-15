"""
Data Detection Agent using LangGraph
Detects and processes files in the data folder:
- Images: Analyzed using VLM (qwen/qwen3-vl-4b via LM Studio)
- PDFs: Parsed and described in chunks
- MP3: Transcribed using Whisper and described in chunks
Outputs unified format for vector storage with chunking and linking
"""

import os
import base64
import json
import re
import shutil
import time
from pathlib import Path
from typing import TypedDict, List, Dict, Any, Literal, Optional
from datetime import datetime
from concurrent.futures import ThreadPoolExecutor, as_completed
from watchdog.observers import Observer
from watchdog.events import FileSystemEventHandler

import httpx
from langgraph.graph import StateGraph, END
from langchain_core.messages import HumanMessage, AIMessage
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from pypdf import PdfReader
import whisper
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams, PointStruct


# Chunk structure with linking
class Chunk(TypedDict):
    chunk_id: str
    file_path: str
    file_name: str
    chunk_index: int
    chunk_type: Literal["image", "pdf_page", "pdf_text", "audio_segment", "audio_text", "unknown"]
    content: str
    description: str
    metadata: Dict[str, Any]
    # Linking information
    parent_file_id: str
    previous_chunk_id: Optional[str]
    next_chunk_id: Optional[str]
    total_chunks: int
    # Timestamp information
    chunking_time: str  # ISO format timestamp when chunk was created
    file_date: Optional[str]  # File creation/modification date if available


# Unified output format for all processed files
class ProcessedFile(TypedDict):
    file_id: str
    file_path: str
    file_type: Literal["image", "pdf", "audio", "unknown"]
    file_name: str
    file_size: int
    processed_at: str
    description: str
    metadata: Dict[str, Any]
    content_summary: str
    chunks: List[Chunk]  # Chunks with linking
    total_chunks: int


# Agent State
class AgentState(TypedDict):
    files_to_process: List[str]
    processed_files: List[ProcessedFile]
    current_file: str
    current_file_type: str
    error_log: List[str]
    all_chunks: List[Chunk]  # All chunks across all files for linking
    embedded_chunks: List[Dict[str, Any]]  # Chunks with embeddings ready for Qdrant
    organized_files: List[Dict[str, str]]  # Files organized into structured folders


class DataDetectionAgent:
    """Agent that detects and processes files in the data folder"""
    
    def __init__(
        self,
        data_folder: str = "data",
        cleaned_data_folder: str = "data_cleaned",
        lm_studio_url: str = "http://localhost:1234/v1",
        vlm_model: str = "qwen/qwen3-vl-4b",
        embedding_model: str = "text-embedding-qwen3-embedding-4b",
        whisper_model: str = "base",
        chunk_size: int = 1000,  # Characters per text chunk
        chunk_overlap: int = 200,  # Overlap between chunks
        qdrant_host: str = "localhost",
        qdrant_port: int = 6333,
        collection_name: str = "medtech_chunks",
        enable_file_watcher: bool = True  # Enable automatic processing of new files
    ):
        self.data_folder = Path(data_folder)
        self.cleaned_data_folder = Path(cleaned_data_folder)
        self.lm_studio_url = lm_studio_url
        self.vlm_model = vlm_model
        self.embedding_model = embedding_model
        self.whisper_model = whisper_model
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.collection_name = collection_name
        self.enable_file_watcher = enable_file_watcher
        
        # Create cleaned data folder structure
        self.cleaned_data_folder.mkdir(exist_ok=True)
        
        # Initialize Whisper model
        print(f"Loading Whisper model: {whisper_model}...")
        self.whisper_model_instance = whisper.load_model(whisper_model)
        
        # Initialize VLM client (LM Studio)
        self.vlm_client = ChatOpenAI(
            base_url=lm_studio_url,
            api_key="lm-studio",  # LM Studio doesn't require real API key
            model=vlm_model,
            temperature=0.7,
            max_tokens=1500  # Reduced for faster chunk processing
        )
        
        # Initialize Embedding client (LM Studio)
        print(f"Initializing embedding client with model: {embedding_model}...")
        # Store embedding config for direct API calls
        self.embedding_model_name = embedding_model
        self.embedding_base_url = lm_studio_url
        # Use direct API calls for LM Studio (more reliable)
        print(f"  Using direct API calls to LM Studio")
        self.embedding_client = None  # Not using OpenAIEmbeddings for LM Studio
        
        # Initialize Qdrant client
        print(f"Connecting to Qdrant at {qdrant_host}:{qdrant_port}...")
        self.qdrant_client = QdrantClient(
            host=qdrant_host,
            port=qdrant_port
        )
        
        # Initialize Qdrant collection
        self._init_qdrant_collection()
        
        # Build the graph
        self.graph = self._build_graph()
        
        # Initialize file watcher if enabled
        self.file_watcher = None
        if self.enable_file_watcher:
            self._setup_file_watcher()
    
    def _setup_file_watcher(self):
        """Setup file watcher to automatically process new files"""
        class DataFileHandler(FileSystemEventHandler):
            def __init__(self, agent):
                self.agent = agent
                self.processed_files = set()
            
            def on_created(self, event):
                if event.is_directory:
                    return
                
                file_path = Path(event.src_path)
                # Wait a bit for file to be fully written
                time.sleep(1)
                
                if file_path.exists() and file_path not in self.processed_files:
                    print(f"\n📁 New file detected: {file_path.name}")
                    self.processed_files.add(file_path)
                    # Process the new file
                    self.agent.process_single_file(str(file_path))
        
        self.file_watcher = Observer()
        handler = DataFileHandler(self)
        self.file_watcher.schedule(handler, str(self.data_folder), recursive=False)
        self.file_watcher.start()
        print(f"👁️  File watcher active on '{self.data_folder}' folder")
    
    def stop_file_watcher(self):
        """Stop the file watcher"""
        if self.file_watcher:
            self.file_watcher.stop()
            self.file_watcher.join()
            print("👁️  File watcher stopped")
    
    def _determine_category_and_domain(self, file_path: str, description: str, metadata: Dict[str, Any]) -> tuple[str, str]:
        """Determine the category and domain for file organization using LLM"""
        file_name = Path(file_path).name
        file_type = metadata.get("file_type", "unknown")
        
        # Build context for category and domain determination
        context = f"""
File Name: {file_name}
File Type: {file_type}
Description: {description[:500]}

Based on this information, determine:
1. CATEGORY (main life area): study, work, life, health, sport, entertainment, finance, etc.
2. DOMAIN (specific subject): mathematics, statistics, physics, chemistry, biology, medicine, 
   engineering, computer_science, language, history, literature, etc.

Categories:
- study: Educational materials, courses, exams, learning resources
- work: Professional documents, projects, reports, business materials
- life: Personal documents, hobbies, general life organization
- health: Medical records, fitness, wellness, health information
- sport: Sports-related content, training, competitions
- entertainment: Movies, music, games, leisure activities
- finance: Financial documents, budgets, investments

Respond in format: CATEGORY|DOMAIN
Example: study|mathematics
"""
        
        try:
            messages = [
                HumanMessage(content=context)
            ]
            response = self.vlm_client.invoke(messages)
            result = response.content.strip() if hasattr(response, 'content') else str(response).strip()
            
            # Parse category and domain
            if '|' in result:
                parts = result.split('|')
                category = parts[0].strip().lower()
                domain = parts[1].strip().lower() if len(parts) > 1 else "general"
            else:
                # Try to extract from response
                category = "life"  # Default
                domain = result.lower()
            
            # Clean up names
            category = re.sub(r'[^a-z0-9_]', '', category.replace(' ', '_'))
            domain = re.sub(r'[^a-z0-9_]', '', domain.replace(' ', '_'))
            
            if not category or len(category) < 2:
                category = "life"
            if not domain or len(domain) < 3:
                domain = "general"
            
            return category, domain
        except Exception as e:
            print(f"⚠️  Error determining category/domain: {e}, using defaults")
            return "life", "general"
    
    def _organize_file(self, file_path: str, processed_file: ProcessedFile) -> Dict[str, str]:
        """Organize file into structured folder based on category and domain"""
        try:
            # Determine category and domain
            category, domain = self._determine_category_and_domain(
                file_path,
                processed_file.get("description", ""),
                processed_file.get("metadata", {})
            )
            
            print(f"📂 Organizing file: {category}/{domain}")
            
            # Create category folder
            category_folder = self.cleaned_data_folder / category
            category_folder.mkdir(exist_ok=True)
            
            # Create domain folder under category
            domain_folder = category_folder / domain
            domain_folder.mkdir(exist_ok=True)
            
            # Create subfolder by file type
            file_type = processed_file.get("file_type", "unknown")
            type_folder = domain_folder / file_type
            type_folder.mkdir(exist_ok=True)
            
            # Copy file to organized location
            source_path = Path(file_path)
            dest_path = type_folder / source_path.name
            
            # Handle name conflicts
            counter = 1
            original_dest = dest_path
            while dest_path.exists():
                stem = original_dest.stem
                suffix = original_dest.suffix
                dest_path = type_folder / f"{stem}_{counter}{suffix}"
                counter += 1
            
            shutil.copy2(source_path, dest_path)
            
            # Save metadata file
            metadata_file = dest_path.with_suffix('.json')
            with open(metadata_file, 'w', encoding='utf-8') as f:
                json.dump({
                    "original_path": str(file_path),
                    "organized_path": str(dest_path),
                    "category": category,
                    "domain": domain,
                    "file_type": file_type,
                    "file_id": processed_file.get("file_id"),
                    "processed_at": processed_file.get("processed_at"),
                    "description": processed_file.get("description"),
                    "metadata": processed_file.get("metadata"),
                    "total_chunks": processed_file.get("total_chunks", 0)
                }, f, indent=2, ensure_ascii=False)
            
            print(f"✅ File organized: {category}/{domain}/{file_type}/{dest_path.name}")
            
            return {
                "original_path": str(file_path),
                "organized_path": str(dest_path),
                "category": category,
                "domain": domain,
                "file_type": file_type
            }
            
        except Exception as e:
            print(f"❌ Error organizing file: {e}")
            return {
                "original_path": str(file_path),
                "organized_path": str(file_path),
                "category": "life",
                "domain": "general",
                "file_type": "unknown",
                "error": str(e)
            }
    
    def process_single_file(self, file_path: str):
        """Process a single file (for file watcher)"""
        print(f"\n🔄 Processing new file: {Path(file_path).name}")
        
        # Create a minimal state for single file processing
        state: AgentState = {
            "files_to_process": [file_path],
            "processed_files": [],
            "current_file": "",
            "current_file_type": "",
            "error_log": [],
            "all_chunks": [],
            "embedded_chunks": [],
            "organized_files": []
        }
        
        # Process the file through the graph
        try:
            final_state = self.graph.invoke(state)
            
            # Organize the processed file
            if final_state["processed_files"]:
                processed_file = final_state["processed_files"][0]
                organized = self._organize_file(file_path, processed_file)
                print(f"✅ File processed and organized: {organized['domain']}/{organized['file_type']}")
        except Exception as e:
            print(f"❌ Error processing file: {e}")
    
    def _init_qdrant_collection(self):
        """Initialize or get Qdrant collection"""
        try:
            # Check if collection exists
            collections = self.qdrant_client.get_collections().collections
            collection_names = [col.name for col in collections]
            
            if self.collection_name not in collection_names:
                print(f"  Creating collection '{self.collection_name}'...")
                
                # Get embedding dimension from test embedding
                embedding_dim = None
                try:
                    print(f"    Testing embedding model...")
                    test_embedding = self._embed_text("test")
                    embedding_dim = len(test_embedding)
                    print(f"    ✅ Embedding dimension detected: {embedding_dim}")
                except Exception as embed_error:
                    print(f"    ⚠️  Could not test embedding: {embed_error}")
                    print(f"    Collection will be created on first embedding with correct dimension")
                    return  # Skip collection creation, will be done on first embedding
                
                # Create collection with correct dimension
                self.qdrant_client.create_collection(
                    collection_name=self.collection_name,
                    vectors_config=VectorParams(
                        size=embedding_dim,
                        distance=Distance.COSINE
                    )
                )
                print(f"  ✅ Collection '{self.collection_name}' created (dimension: {embedding_dim})")
            else:
                # Collection exists - verify dimension matches
                collection_info = self.qdrant_client.get_collection(self.collection_name)
                existing_dim = collection_info.config.params.vectors.size
                print(f"  ✅ Collection '{self.collection_name}' already exists (dimension: {existing_dim})")
                
                # Test if dimension is correct
                try:
                    test_embedding = self._embed_text("test")
                    actual_dim = len(test_embedding)
                    if actual_dim != existing_dim:
                        print(f"  ⚠️  Dimension mismatch! Collection has {existing_dim}, but model produces {actual_dim}")
                        print(f"  Deleting and recreating collection with correct dimension...")
                        self.qdrant_client.delete_collection(self.collection_name)
                        self.qdrant_client.create_collection(
                            collection_name=self.collection_name,
                            vectors_config=VectorParams(
                                size=actual_dim,
                                distance=Distance.COSINE
                            )
                        )
                        print(f"  ✅ Collection recreated with correct dimension: {actual_dim}")
                except Exception as e:
                    print(f"  ⚠️  Could not verify dimension: {e}")
        except Exception as e:
            print(f"  ⚠️  Warning: Could not initialize Qdrant collection: {e}")
            print(f"     Collection will be created automatically on first embedding")
            print(f"     Make sure Qdrant is running: docker run -p 6333:6333 qdrant/qdrant")
    
    def _generate_file_id(self, file_path: str) -> str:
        """Generate unique file ID"""
        return f"file_{hash(file_path) % 1000000:06d}"
    
    def _generate_chunk_id(self, file_id: str, chunk_index: int) -> str:
        """Generate unique chunk ID"""
        return f"{file_id}_chunk_{chunk_index:04d}"
    
    def _get_file_date(self, file_path: str) -> Optional[str]:
        """Get file creation/modification date from file metadata"""
        try:
            file_path_obj = Path(file_path)
            if file_path_obj.exists():
                # Try to get creation time (Windows) or modification time (Unix)
                stat = file_path_obj.stat()
                # Use modification time as fallback, or creation time if available
                file_time = stat.st_mtime  # Modification time
                try:
                    # Try to get creation time (Windows)
                    if hasattr(stat, 'st_birthtime'):
                        file_time = stat.st_birthtime
                except:
                    pass
                
                return datetime.fromtimestamp(file_time).isoformat()
        except Exception as e:
            print(f"  ⚠️  Could not get file date: {e}")
        return None
    
    def _embed_text(self, text: str) -> List[float]:
        """Embed text using LM Studio API directly"""
        # Ensure text is a string
        if not isinstance(text, str):
            text = str(text)
        
        # Direct API call to LM Studio (matching the curl format)
        try:
            response = httpx.post(
                f"{self.embedding_base_url}/embeddings",
                json={
                    "model": self.embedding_model_name,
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
            raise Exception(f"Error embedding text: {e}")
    
    def _split_text_into_chunks(self, text: str, chunk_type: str) -> List[str]:
        """Split text into overlapping chunks"""
        if len(text) <= self.chunk_size:
            return [text]
        
        chunks = []
        start = 0
        
        while start < len(text):
            end = start + self.chunk_size
            
            # Try to break at sentence boundary
            if end < len(text):
                # Look for sentence endings
                sentence_end = max(
                    text.rfind('.', start, end),
                    text.rfind('!', start, end),
                    text.rfind('?', start, end),
                    text.rfind('\n', start, end)
                )
                if sentence_end > start:
                    end = sentence_end + 1
            
            chunk = text[start:end].strip()
            if chunk:
                chunks.append(chunk)
            
            # Move start with overlap
            start = end - self.chunk_overlap
            if start >= len(text):
                break
        
        return chunks
    
    def _build_graph(self) -> StateGraph:
        """Build the LangGraph workflow"""
        workflow = StateGraph(AgentState)
        
        # Add nodes
        workflow.add_node("detect_files", self.detect_files)
        workflow.add_node("classify_file", self.classify_file)
        workflow.add_node("process_image", self.process_image)
        workflow.add_node("process_pdf", self.process_pdf)
        workflow.add_node("process_audio", self.process_audio)
        workflow.add_node("embed_and_store", self.embed_and_store_chunks)
        workflow.add_node("finalize", self.finalize_processing)
        
        # Set entry point
        workflow.set_entry_point("detect_files")
        
        # Add edges
        workflow.add_edge("detect_files", "classify_file")
        
        # Add node for unknown file types
        workflow.add_node("process_unknown", self.process_unknown)
        
        # Conditional routing based on file type
        workflow.add_conditional_edges(
            "classify_file",
            self.route_by_file_type,
            {
                "image": "process_image",
                "pdf": "process_pdf",
                "audio": "process_audio",
                "unknown": "process_unknown",
                "skip": "finalize"
            }
        )
        
        workflow.add_edge("process_image", "embed_and_store")
        workflow.add_edge("process_pdf", "embed_and_store")
        workflow.add_edge("process_audio", "embed_and_store")
        workflow.add_edge("process_unknown", "embed_and_store")
        workflow.add_edge("embed_and_store", "finalize")
        
        # Loop back to process more files or end
        workflow.add_conditional_edges(
            "finalize",
            self.should_continue,
            {
                "continue": "classify_file",
                "end": END
            }
        )
        
        return workflow.compile()
    
    def should_continue(self, state: AgentState) -> str:
        """Check if there are more files to process"""
        return "continue" if state["files_to_process"] else "end"
    
    def detect_files(self, state: AgentState) -> AgentState:
        """Detect all files in the data folder"""
        print("🔍 Detecting files in data folder...")
        
        files = []
        if not self.data_folder.exists():
            print(f"⚠️  Warning: Data folder '{self.data_folder}' does not exist!")
        else:
            for file_path in self.data_folder.iterdir():
                if file_path.is_file():
                    files.append(str(file_path))
        
        if files:
            print(f"Found {len(files)} files: {[Path(f).name for f in files]}")
        else:
            print("⚠️  No files found in data folder!")
        
        return {
            **state,
            "files_to_process": files,
            "processed_files": [],
            "error_log": [],
            "all_chunks": [],
            "embedded_chunks": [],
            "organized_files": []
        }
    
    def classify_file(self, state: AgentState) -> AgentState:
        """Classify the next file to process"""
        if not state["files_to_process"]:
            return {**state, "current_file": None, "current_file_type": "skip"}
        
        file_path = state["files_to_process"][0]
        file_ext = Path(file_path).suffix.lower()
        
        file_type = "unknown"  # Default to unknown, will be processed by VLM
        if file_ext in [".png", ".jpg", ".jpeg", ".gif", ".bmp", ".webp"]:
            file_type = "image"
        elif file_ext == ".pdf":
            file_type = "pdf"
        elif file_ext in [".mp3", ".wav", ".m4a", ".flac", ".ogg"]:
            file_type = "audio"
        
        if file_type == "unknown":
            print(f"📄 Classifying: {Path(file_path).name} as unknown (will use VLM)")
        else:
            print(f"📄 Classifying: {Path(file_path).name} as {file_type}")
        
        return {
            **state,
            "current_file": file_path,
            "current_file_type": file_type,
            "files_to_process": state["files_to_process"][1:]
        }
    
    def route_by_file_type(self, state: AgentState) -> str:
        """Route to appropriate processor based on file type"""
        return state.get("current_file_type", "skip")
    
    def process_image(self, state: AgentState) -> AgentState:
        """Process image using VLM (single chunk for images)"""
        file_path = state["current_file"]
        print(f"🖼️  Processing image: {Path(file_path).name}")
        
        try:
            file_id = self._generate_file_id(file_path)
            file_info = Path(file_path)
            
            # Read and encode image
            with open(file_path, "rb") as f:
                image_data = f.read()
            
            image_base64 = base64.b64encode(image_data).decode('utf-8')
            # Determine MIME type based on extension
            ext = Path(file_path).suffix.lower()
            mime_map = {
                ".png": "image/png",
                ".jpg": "image/jpeg",
                ".jpeg": "image/jpeg",
                ".gif": "image/gif",
                ".bmp": "image/bmp",
                ".webp": "image/webp"
            }
            image_mime = mime_map.get(ext, "image/png")
            
            # Prepare message for VLM (chunked prompt for faster response)
            messages = [
                HumanMessage(
                    content=[
                        {
                            "type": "text",
                            "text": "Analyze this image. Describe: 1) All visible text, 2) Layout and structure, 3) Key visual elements, 4) Important information. Be concise but complete."
                        },
                        {
                            "type": "image_url",
                            "image_url": {
                                "url": f"data:{image_mime};base64,{image_base64}"
                            }
                        }
                    ]
                )
            ]
            
            # Call VLM
            print("  Calling VLM for image analysis...")
            response = self.vlm_client.invoke(messages)
            description = response.content if hasattr(response, 'content') else str(response)
            
            # Create single chunk for image
            chunk_id = self._generate_chunk_id(file_id, 0)
            file_date = self._get_file_date(file_path)
            chunk: Chunk = {
                "chunk_id": chunk_id,
                "file_path": str(file_path),
                "file_name": file_info.name,
                "chunk_index": 0,
                "chunk_type": "image",
                "content": f"Image: {file_info.name}",
                "description": description,
                "metadata": {
                    "format": image_mime,
                    "vlm_model": self.vlm_model
                },
                "parent_file_id": file_id,
                "previous_chunk_id": None,
                "next_chunk_id": None,
                "total_chunks": 1,
                "chunking_time": datetime.now().isoformat(),
                "file_date": file_date
            }
            
            # Create processed file entry
            processed_file: ProcessedFile = {
                "file_id": file_id,
                "file_path": str(file_path),
                "file_type": "image",
                "file_name": file_info.name,
                "file_size": file_info.stat().st_size,
                "processed_at": datetime.now().isoformat(),
                "description": description,
                "metadata": {
                    "format": image_mime,
                    "vlm_model": self.vlm_model
                },
                "content_summary": description[:500] + "..." if len(description) > 500 else description,
                "chunks": [chunk],
                "total_chunks": 1
            }
            
            print(f"✅ Image processed successfully (1 chunk)")
            
            return {
                **state,
                "processed_files": state["processed_files"] + [processed_file],
                "all_chunks": state["all_chunks"] + [chunk]
            }
            
        except Exception as e:
            error_msg = f"Error processing image {file_path}: {str(e)}"
            print(f"❌ {error_msg}")
            return {
                **state,
                "error_log": state["error_log"] + [error_msg]
            }
    
    def process_pdf(self, state: AgentState) -> AgentState:
        """Process PDF file in chunks"""
        file_path = state["current_file"]
        print(f"📄 Processing PDF: {Path(file_path).name}")
        
        try:
            file_id = self._generate_file_id(file_path)
            file_info = Path(file_path)
            
            # Read PDF
            reader = PdfReader(file_path)
            
            # Extract text from all pages
            pages_text = []
            for page_num, page in enumerate(reader.pages, 1):
                text = page.extract_text()
                if text.strip():
                    pages_text.append((page_num, text))
            
            # Get metadata
            metadata = reader.metadata if reader.metadata else {}
            full_text = "\n\n".join([f"Page {p}: {t}" for p, t in pages_text])
            
            # Process each page as a chunk
            chunks = []
            file_description_parts = []
            
            for idx, (page_num, page_text) in enumerate(pages_text):
                print(f"  Processing page {page_num}/{len(pages_text)}...")
                
                # Create chunk
                chunk_id = self._generate_chunk_id(file_id, idx)
                previous_chunk_id = chunks[-1]["chunk_id"] if chunks else None
                
                # Generate description for this page chunk
                messages = [
                    HumanMessage(
                        content=f"""Analyze this PDF page excerpt. Provide a concise description covering:
1. Main topics and key information
2. Important details and data
3. Context and purpose

Page {page_num} Content:
{page_text[:self.chunk_size]}

Be specific and concise."""
                    )
                ]
                
                response = self.vlm_client.invoke(messages)
                chunk_description = response.content if hasattr(response, 'content') else str(response)
                file_description_parts.append(f"Page {page_num}: {chunk_description[:200]}")
                
                file_date = self._get_file_date(file_path)
                chunk: Chunk = {
                    "chunk_id": chunk_id,
                    "file_path": str(file_path),
                    "file_name": file_info.name,
                    "chunk_index": idx,
                    "chunk_type": "pdf_page",
                    "content": page_text,
                    "description": chunk_description,
                    "metadata": {
                        "page_number": page_num,
                        "text_length": len(page_text)
                    },
                    "parent_file_id": file_id,
                    "previous_chunk_id": previous_chunk_id,
                    "next_chunk_id": None,
                    "total_chunks": len(pages_text),
                    "chunking_time": datetime.now().isoformat(),
                    "file_date": file_date
                }
                
                # Link previous chunk
                if previous_chunk_id:
                    chunks[-1]["next_chunk_id"] = chunk_id
                
                chunks.append(chunk)
            
            # Generate overall file description
            overall_description = f"PDF Document: {file_info.name}\n\n" + "\n".join(file_description_parts[:5])
            if len(file_description_parts) > 5:
                overall_description += f"\n... and {len(file_description_parts) - 5} more pages"
            
            # Create processed file entry
            processed_file: ProcessedFile = {
                "file_id": file_id,
                "file_path": str(file_path),
                "file_type": "pdf",
                "file_name": file_info.name,
                "file_size": file_info.stat().st_size,
                "processed_at": datetime.now().isoformat(),
                "description": overall_description,
                "metadata": {
                    "num_pages": len(reader.pages),
                    "author": metadata.get("/Author", "Unknown"),
                    "title": metadata.get("/Title", "Unknown"),
                    "subject": metadata.get("/Subject", "Unknown"),
                    "creator": metadata.get("/Creator", "Unknown"),
                    "text_length": len(full_text)
                },
                "content_summary": full_text[:500] + "..." if len(full_text) > 500 else full_text,
                "chunks": chunks,
                "total_chunks": len(chunks)
            }
            
            print(f"✅ PDF processed successfully ({len(chunks)} chunks from {len(reader.pages)} pages)")
            
            return {
                **state,
                "processed_files": state["processed_files"] + [processed_file],
                "all_chunks": state["all_chunks"] + chunks
            }
            
        except Exception as e:
            error_msg = f"Error processing PDF {file_path}: {str(e)}"
            print(f"❌ {error_msg}")
            return {
                **state,
                "error_log": state["error_log"] + [error_msg]
            }
    
    def process_audio(self, state: AgentState) -> AgentState:
        """Process audio file using Whisper in chunks"""
        file_path = state["current_file"]
        print(f"🎵 Processing audio: {Path(file_path).name}")
        
        try:
            file_id = self._generate_file_id(file_path)
            file_info = Path(file_path)
            
            # Transcribe audio using Whisper
            print("  Transcribing audio...")
            result = self.whisper_model_instance.transcribe(file_path)
            transcription = result["text"]
            language = result.get("language", "unknown")
            segments = result.get("segments", [])
            
            # Split transcription into chunks
            text_chunks = self._split_text_into_chunks(transcription, "audio_text")
            
            # Process each chunk
            chunks = []
            file_description_parts = []
            
            for idx, chunk_text in enumerate(text_chunks):
                print(f"  Processing chunk {idx + 1}/{len(text_chunks)}...")
                
                chunk_id = self._generate_chunk_id(file_id, idx)
                previous_chunk_id = chunks[-1]["chunk_id"] if chunks else None
                
                # Generate description for this chunk
                messages = [
                    HumanMessage(
                        content=f"""Analyze this audio transcription segment. Provide a concise description covering:
1. Main topics and key information
2. Important details and messages
3. Context and purpose

Transcription Segment:
{chunk_text}

Language: {language}
Be specific and concise."""
                    )
                ]
                
                response = self.vlm_client.invoke(messages)
                chunk_description = response.content if hasattr(response, 'content') else str(response)
                file_description_parts.append(f"Segment {idx + 1}: {chunk_description[:200]}")
                
                # Find corresponding segment timing if available
                segment_meta = {}
                if segments:
                    # Try to match chunk to segment
                    for seg in segments:
                        if chunk_text[:50] in seg.get("text", ""):
                            segment_meta = {
                                "start_time": seg.get("start", 0),
                                "end_time": seg.get("end", 0)
                            }
                            break
                
                file_date = self._get_file_date(file_path)
                chunk: Chunk = {
                    "chunk_id": chunk_id,
                    "file_path": str(file_path),
                    "file_name": file_info.name,
                    "chunk_index": idx,
                    "chunk_type": "audio_text",
                    "content": chunk_text,
                    "description": chunk_description,
                    "metadata": {
                        "language": language,
                        "text_length": len(chunk_text),
                        **segment_meta
                    },
                    "parent_file_id": file_id,
                    "previous_chunk_id": previous_chunk_id,
                    "next_chunk_id": None,
                    "total_chunks": len(text_chunks),
                    "chunking_time": datetime.now().isoformat(),
                    "file_date": file_date
                }
                
                # Link previous chunk
                if previous_chunk_id:
                    chunks[-1]["next_chunk_id"] = chunk_id
                
                chunks.append(chunk)
            
            # Generate overall file description
            overall_description = f"Audio: {file_info.name}\nLanguage: {language}\n\n" + "\n".join(file_description_parts[:5])
            if len(file_description_parts) > 5:
                overall_description += f"\n... and {len(file_description_parts) - 5} more segments"
            
            # Create processed file entry
            processed_file: ProcessedFile = {
                "file_id": file_id,
                "file_path": str(file_path),
                "file_type": "audio",
                "file_name": file_info.name,
                "file_size": file_info.stat().st_size,
                "processed_at": datetime.now().isoformat(),
                "description": overall_description,
                "metadata": {
                    "transcription": transcription,
                    "language": language,
                    "duration": result.get("duration", 0),
                    "whisper_model": self.whisper_model,
                    "num_segments": len(segments)
                },
                "content_summary": transcription[:500] + "..." if len(transcription) > 500 else transcription,
                "chunks": chunks,
                "total_chunks": len(chunks)
            }
            
            print(f"✅ Audio processed successfully ({len(chunks)} chunks, Language: {language})")
            
            return {
                **state,
                "processed_files": state["processed_files"] + [processed_file],
                "all_chunks": state["all_chunks"] + chunks
            }
            
        except Exception as e:
            error_msg = f"Error processing audio {file_path}: {str(e)}"
            print(f"❌ {error_msg}")
            return {
                **state,
                "error_log": state["error_log"] + [error_msg]
            }
    
    def process_unknown(self, state: AgentState) -> AgentState:
        """Process unknown file type using VLM (VLM can handle various file types)"""
        file_path = state["current_file"]
        print(f"❓ Processing unknown file type: {Path(file_path).name}")
        
        try:
            file_id = self._generate_file_id(file_path)
            file_info = Path(file_path)
            file_ext = file_info.suffix.lower()
            
            # Try to read file as text first
            try:
                with open(file_path, 'r', encoding='utf-8', errors='ignore') as f:
                    file_content = f.read(5000)  # Read first 5000 chars
                content_type = "text"
            except:
                # If not text, try binary
                try:
                    with open(file_path, 'rb') as f:
                        file_data = f.read(1024)  # Read first 1KB
                    file_content = base64.b64encode(file_data).decode('utf-8')
                    content_type = "binary"
                except Exception as e:
                    raise Exception(f"Could not read file: {e}")
            
            # Prepare prompt for VLM
            if content_type == "text":
                prompt = f"""Analyze this file content. Provide a detailed description covering:
1. File type and format
2. Main content and purpose
3. Key information and important details
4. Structure and organization

File: {file_info.name}
Extension: {file_ext}

Content Preview:
{file_content}

Provide a comprehensive analysis."""
            else:
                prompt = f"""Analyze this file. Provide a detailed description covering:
1. File type and format (based on extension and binary data)
2. Likely purpose and content type
3. Any identifiable information

File: {file_info.name}
Extension: {file_ext}
Size: {file_info.stat().st_size} bytes
Content Type: Binary (first 1KB encoded)

Provide your best analysis of what this file might contain."""
            
            messages = [HumanMessage(content=prompt)]
            
            # Call VLM
            print("  Calling VLM for file analysis...")
            response = self.vlm_client.invoke(messages)
            description = response.content if hasattr(response, 'content') else str(response)
            
            # Create single chunk for unknown file
            chunk_id = self._generate_chunk_id(file_id, 0)
            file_date = self._get_file_date(file_path)
            chunk: Chunk = {
                "chunk_id": chunk_id,
                "file_path": str(file_path),
                "file_name": file_info.name,
                "chunk_index": 0,
                "chunk_type": "unknown",
                "content": file_content if content_type == "text" else f"Binary file: {file_info.name}",
                "description": description,
                "metadata": {
                    "file_extension": file_ext,
                    "content_type": content_type,
                    "file_size": file_info.stat().st_size,
                    "vlm_model": self.vlm_model
                },
                "parent_file_id": file_id,
                "previous_chunk_id": None,
                "next_chunk_id": None,
                "total_chunks": 1,
                "chunking_time": datetime.now().isoformat(),
                "file_date": file_date
            }
            
            # Create processed file entry
            processed_file: ProcessedFile = {
                "file_id": file_id,
                "file_path": str(file_path),
                "file_type": "unknown",
                "file_name": file_info.name,
                "file_size": file_info.stat().st_size,
                "processed_at": datetime.now().isoformat(),
                "description": description,
                "metadata": {
                    "file_extension": file_ext,
                    "content_type": content_type,
                    "vlm_model": self.vlm_model
                },
                "content_summary": description[:500] + "..." if len(description) > 500 else description,
                "chunks": [chunk],
                "total_chunks": 1
            }
            
            print(f"✅ Unknown file processed successfully (1 chunk)")
            
            return {
                **state,
                "processed_files": state["processed_files"] + [processed_file],
                "all_chunks": state["all_chunks"] + [chunk]
            }
            
        except Exception as e:
            error_msg = f"Error processing unknown file {file_path}: {str(e)}"
            print(f"❌ {error_msg}")
            return {
                **state,
                "error_log": state["error_log"] + [error_msg]
            }
    
    def embed_and_store_chunks(self, state: AgentState) -> AgentState:
        """Embed chunks and store in Qdrant"""
        # Get the last processed file's chunks
        if not state["processed_files"]:
            return state
        
        last_file = state["processed_files"][-1]
        chunks_to_embed = last_file.get("chunks", [])
        
        if not chunks_to_embed:
            return state
        
        print(f"🔗 Embedding and storing {len(chunks_to_embed)} chunks in Qdrant...")
        
        try:
            # Ensure collection exists with correct dimension
            try:
                collections = self.qdrant_client.get_collections().collections
                collection_names = [col.name for col in collections]
                
                # Get actual dimension from first embedding
                first_text = f"{chunks_to_embed[0]['description']}\n\nContent: {chunks_to_embed[0]['content'][:500]}"
                first_embedding = self._embed_text(first_text)
                actual_dim = len(first_embedding)
                
                if self.collection_name not in collection_names:
                    # Collection doesn't exist - create it
                    print(f"  Collection doesn't exist, creating with dimension: {actual_dim}...")
                    self.qdrant_client.create_collection(
                        collection_name=self.collection_name,
                        vectors_config=VectorParams(
                            size=actual_dim,
                            distance=Distance.COSINE
                        )
                    )
                    print(f"  ✅ Collection created with dimension: {actual_dim}")
                else:
                    # Collection exists - verify dimension matches
                    collection_info = self.qdrant_client.get_collection(self.collection_name)
                    existing_dim = collection_info.config.params.vectors.size
                    
                    if actual_dim != existing_dim:
                        print(f"  ⚠️  Dimension mismatch! Collection has {existing_dim}, but model produces {actual_dim}")
                        print(f"  Deleting and recreating collection with correct dimension...")
                        self.qdrant_client.delete_collection(self.collection_name)
                        self.qdrant_client.create_collection(
                            collection_name=self.collection_name,
                            vectors_config=VectorParams(
                                size=actual_dim,
                                distance=Distance.COSINE
                            )
                        )
                        print(f"  ✅ Collection recreated with correct dimension: {actual_dim}")
                    else:
                        print(f"  ✅ Collection dimension verified: {actual_dim}")
            except Exception as coll_error:
                print(f"  ⚠️  Collection check error: {coll_error}")
                import traceback
                print(f"     Details: {traceback.format_exc()}")
            
            # Parallel embedding function
            def embed_single_chunk(chunk_data):
                """Embed a single chunk (for parallel processing)"""
                idx, chunk = chunk_data
                # Prepare text for embedding (combine content and description)
                text_to_embed = f"{chunk['description']}\n\nContent: {chunk['content'][:500]}"
                
                try:
                    embedding = self._embed_text(text_to_embed)
                    return (idx, chunk, embedding, None)
                except Exception as embed_err:
                    # Try with just description if full text fails
                    try:
                        embedding = self._embed_text(chunk['description'])
                        return (idx, chunk, embedding, None)
                    except Exception as retry_err:
                        return (idx, chunk, None, f"Error embedding chunk {chunk['chunk_id']}: {retry_err}")
            
            # Parallel embedding using ThreadPoolExecutor
            points = []
            max_workers = min(5, len(chunks_to_embed))  # Limit to 5 parallel workers to avoid overwhelming API
            
            print(f"  Embedding {len(chunks_to_embed)} chunks in parallel (max {max_workers} workers)...")
            
            with ThreadPoolExecutor(max_workers=max_workers) as executor:
                # Submit all embedding tasks
                future_to_chunk = {
                    executor.submit(embed_single_chunk, (idx, chunk)): (idx, chunk)
                    for idx, chunk in enumerate(chunks_to_embed)
                }
                
                # Collect results as they complete
                completed = 0
                for future in as_completed(future_to_chunk):
                    completed += 1
                    if completed % max(1, len(chunks_to_embed) // 10) == 0:
                        print(f"  Progress: {completed}/{len(chunks_to_embed)} chunks embedded...")
                    
                    try:
                        idx, chunk, embedding, error = future.result()
                        
                        if error:
                            print(f"  ⚠️  {error}")
                            continue
                        
                        if embedding is None:
                            print(f"  ⚠️  Skipping chunk {chunk['chunk_id']} (embedding failed)")
                            continue
                        
                        # Prepare payload for Qdrant
                        payload = {
                            "chunk_id": chunk["chunk_id"],
                            "file_id": chunk["parent_file_id"],
                            "file_path": chunk["file_path"],
                            "file_name": chunk["file_name"],
                            "chunk_index": chunk["chunk_index"],
                            "chunk_type": chunk["chunk_type"],
                            "content": chunk["content"],
                            "description": chunk["description"],
                            "previous_chunk_id": chunk.get("previous_chunk_id"),
                            "next_chunk_id": chunk.get("next_chunk_id"),
                            "total_chunks": chunk["total_chunks"],
                            "chunking_time": chunk.get("chunking_time"),
                            "file_date": chunk.get("file_date"),
                            **chunk["metadata"]  # Include all metadata
                        }
                        
                        # Create point for Qdrant
                        point_id = hash(chunk["chunk_id"]) % (2**63)  # Qdrant uses int64
                        
                        point = PointStruct(
                            id=point_id,
                            vector=embedding,
                            payload=payload
                        )
                        points.append(point)
                        
                    except Exception as e:
                        idx, chunk = future_to_chunk[future]
                        print(f"  ⚠️  Error processing chunk {chunk['chunk_id']}: {e}")
                        continue
            
            if points:
                # Batch upsert to Qdrant
                print(f"  Storing {len(points)} points in Qdrant...")
                self.qdrant_client.upsert(
                    collection_name=self.collection_name,
                    points=points
                )
                
                print(f"✅ Successfully stored {len(points)} chunks in Qdrant collection '{self.collection_name}'")
            else:
                print(f"⚠️  No points to store (all embeddings failed)")
            
            # Track successfully embedded chunks
            embedded_chunk_ids = {hash(chunk["chunk_id"]) % (2**63) for chunk in chunks_to_embed}
            stored_chunks = [
                {
                    "chunk_id": chunk["chunk_id"],
                    "point_id": hash(chunk["chunk_id"]) % (2**63),
                    "stored": hash(chunk["chunk_id"]) % (2**63) in embedded_chunk_ids
                } 
                for chunk in chunks_to_embed
            ]
            
            return {
                **state,
                "embedded_chunks": state["embedded_chunks"] + stored_chunks
            }
            
        except Exception as e:
            error_msg = f"Error embedding/storing chunks: {str(e)}"
            print(f"❌ {error_msg}")
            import traceback
            print(f"   Details: {traceback.format_exc()}")
            return {
                **state,
                "error_log": state["error_log"] + [error_msg]
            }
    
    def finalize_processing(self, state: AgentState) -> AgentState:
        """Finalize processing for current file, organize it, and remove from data folder"""
        # Organize the last processed file if any
        if state["processed_files"]:
            last_file = state["processed_files"][-1]
            file_path = last_file.get("file_path")
            
            if file_path:
                organized = self._organize_file(file_path, last_file)
                state["organized_files"] = state.get("organized_files", []) + [organized]
                
                # Delete file from original data folder after successful organization
                if organized.get("organized_path") and organized.get("organized_path") != file_path:
                    try:
                        original_file = Path(file_path)
                        if original_file.exists() and original_file.is_file():
                            original_file.unlink()
                            print(f"🗑️  Removed original file from data folder: {original_file.name}")
                    except Exception as e:
                        print(f"⚠️  Could not remove original file {file_path}: {e}")
        
        if not state["files_to_process"]:
            # All files processed
            print(f"\n✅ Processing complete! Processed {len(state['processed_files'])} files")
            print(f"   Total chunks embedded: {len(state['embedded_chunks'])}")
            print(f"   Files organized: {len(state.get('organized_files', []))}")
            if state["error_log"]:
                print(f"⚠️  {len(state['error_log'])} errors occurred")
        return state
    
    def run(self) -> tuple[List[ProcessedFile], List[Chunk], List[Dict[str, Any]], List[Dict[str, str]]]:
        """Run the agent"""
        initial_state: AgentState = {
            "files_to_process": [],
            "processed_files": [],
            "current_file": "",
            "current_file_type": "",
            "error_log": [],
            "all_chunks": [],
            "embedded_chunks": []
        }
        
        # Run the graph
        final_state = self.graph.invoke(initial_state)
        
        return (
            final_state["processed_files"], 
            final_state["all_chunks"], 
            final_state["embedded_chunks"],
            final_state.get("organized_files", [])
        )


def save_results(
    processed_files: List[ProcessedFile], 
    all_chunks: List[Chunk],
    output_file: str = "processed_data.json",
    chunks_file: str = "processed_chunks.json"
):
    """Save processed files and chunks to JSON for vector storage"""
    output_path = Path(output_file)
    chunks_path = Path(chunks_file)
    
    # Save files with chunks
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(processed_files, f, indent=2, ensure_ascii=False)
    
    # Save all chunks separately for vector storage
    with open(chunks_path, "w", encoding="utf-8") as f:
        json.dump(all_chunks, f, indent=2, ensure_ascii=False)
    
    print(f"\n💾 Results saved:")
    print(f"   - Files: {output_path}")
    print(f"   - Chunks: {chunks_path} ({len(all_chunks)} chunks)")
    return output_path, chunks_path


if __name__ == "__main__":
    # Initialize agent
    agent = DataDetectionAgent(
        data_folder="data",
        cleaned_data_folder="data_cleaned",
        lm_studio_url="http://localhost:1234/v1",
        vlm_model="qwen/qwen3-vl-4b",
        embedding_model="text-embedding-qwen3-embedding-4b",
        whisper_model="base",
        chunk_size=1000,  # Characters per chunk
        chunk_overlap=200,  # Overlap between chunks
        qdrant_host="localhost",
        qdrant_port=6333,
        collection_name="medtech_chunks",
        enable_file_watcher=True  # Enable automatic processing of new files
    )
    
    # Run agent
    print("🚀 Starting Data Detection Agent with Chunking, Embedding, and Organization...\n")
    
    try:
        processed_files, all_chunks, embedded_chunks, organized_files = agent.run()
        
        # Save results
        if processed_files:
            save_results(processed_files, all_chunks)
            print(f"\n📊 Summary:")
            print(f"   - Total files processed: {len(processed_files)}")
            print(f"   - Total chunks created: {len(all_chunks)}")
            print(f"   - Total chunks embedded: {len(embedded_chunks)}")
            print(f"   - Files organized: {len(organized_files)}")
            print(f"   - Qdrant collection: {agent.collection_name}")
            for pf in processed_files:
                print(f"   - {pf['file_name']} ({pf['file_type']}): {pf['total_chunks']} chunks")
            
            if organized_files:
                print(f"\n📂 Organized Files Structure:")
                for org in organized_files:
                    category = org.get('category', 'life')
                    domain = org.get('domain', 'general')
                    file_type = org.get('file_type', 'unknown')
                    print(f"   - {category}/{domain}/{file_type}/{Path(org['organized_path']).name}")
        else:
            print("\n⚠️  No files were processed")
        
        # Keep file watcher running if enabled
        if agent.enable_file_watcher:
            print(f"\n👁️  File watcher is active. Monitoring '{agent.data_folder}' for new files...")
            print("   Press Ctrl+C to stop")
            try:
                while True:
                    time.sleep(1)
            except KeyboardInterrupt:
                print("\n\n🛑 Stopping file watcher...")
                agent.stop_file_watcher()
    except KeyboardInterrupt:
        print("\n\n🛑 Interrupted by user")
        if agent.enable_file_watcher:
            agent.stop_file_watcher()

