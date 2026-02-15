# Unified Data Format for Qdrant Storage

All chunks stored in Qdrant follow a **unified format** regardless of their source type (image, PDF, or audio). This ensures consistent querying and retrieval for RAG applications.

## Qdrant Payload Structure

Every chunk stored in Qdrant has the following **unified structure**:

```json
{
  // Core unified fields (same for all chunk types)
  "chunk_id": "file_123456_chunk_0001",
  "file_id": "file_123456",
  "file_path": "data/example.pdf",
  "file_name": "example.pdf",
  "chunk_index": 1,
  "chunk_type": "pdf_page",  // or "image", "audio_text", etc.
  "content": "Full chunk content text...",
  "description": "LLM-generated description of the chunk",
  
  // Linking information (same for all types)
  "previous_chunk_id": "file_123456_chunk_0000" | null,
  "next_chunk_id": "file_123456_chunk_0002" | null,
  "total_chunks": 5,
  
  // Timestamp information (same for all types)
  "chunking_time": "2024-01-15T10:30:45.123456",  // ISO format timestamp when chunk was created
  "file_date": "2024-01-10T08:15:22.000000" | null,  // File creation/modification date if available
  
  // Type-specific metadata (varies by chunk_type)
  // These are merged into the payload using **chunk["metadata"]
  "metadata_field_1": "value1",
  "metadata_field_2": "value2",
  ...
}
```

## Chunk Types and Their Metadata

### 1. Image Chunks (`chunk_type: "image"`)

```json
{
  "chunk_id": "file_123456_chunk_0000",
  "file_id": "file_123456",
  "file_path": "data/test.png",
  "file_name": "test.png",
  "chunk_index": 0,
  "chunk_type": "image",
  "content": "Image: test.png",
  "description": "VLM-generated description of the image",
  "previous_chunk_id": null,
  "next_chunk_id": null,
  "total_chunks": 1,
  "format": "image/png",
  "vlm_model": "qwen/qwen3-vl-4b"
}
```

### 2. PDF Chunks (`chunk_type: "pdf_page"`)

```json
{
  "chunk_id": "file_123456_chunk_0001",
  "file_id": "file_123456",
  "file_path": "data/document.pdf",
  "file_name": "document.pdf",
  "chunk_index": 1,
  "chunk_type": "pdf_page",
  "content": "Full text content from page 2...",
  "description": "LLM-generated description of page 2",
  "previous_chunk_id": "file_123456_chunk_0000",
  "next_chunk_id": "file_123456_chunk_0002",
  "total_chunks": 4,
  "page_number": 2,
  "text_length": 1250
}
```

### 3. Audio Chunks (`chunk_type: "audio_text"`)

```json
{
  "chunk_id": "file_123456_chunk_0002",
  "file_id": "file_123456",
  "file_path": "data/audio.mp3",
  "file_name": "audio.mp3",
  "chunk_index": 2,
  "chunk_type": "audio_text",
  "content": "Transcribed text segment...",
  "description": "LLM-generated description of audio segment",
  "previous_chunk_id": "file_123456_chunk_0001",
  "next_chunk_id": "file_123456_chunk_0003",
  "total_chunks": 5,
  "language": "fr",
  "text_length": 850,
  "start_time": 45.2,
  "end_time": 67.8
}
```

## Unified Query Interface

Because all chunks follow the same structure, you can:

1. **Query all chunk types uniformly**:
   ```python
   # This works for images, PDFs, and audio chunks
   results = qdrant_client.query_points(
       collection_name="medtech_chunks",
       query=embedding,
       limit=10
   )
   ```

2. **Filter by chunk type**:
   ```python
   # Get only PDF chunks
   results = qdrant_client.query_points(
       collection_name="medtech_chunks",
       query=embedding,
       query_filter=Filter(
           must=[FieldCondition(key="chunk_type", match=MatchValue(value="pdf_page"))]
       )
   )
   ```

3. **Access consistent fields**:
   - All chunks have: `chunk_id`, `file_id`, `file_name`, `content`, `description`
   - All chunks have linking: `previous_chunk_id`, `next_chunk_id`, `total_chunks`
   - All chunks can be navigated using the linking structure

## Benefits of Unified Format

✅ **Consistent Retrieval**: Same query interface for all content types  
✅ **Type-Agnostic Search**: Search across images, PDFs, and audio simultaneously  
✅ **Reliable RAG**: Predictable structure for context building  
✅ **Easy Filtering**: Filter by `chunk_type` or `file_name` consistently  
✅ **Navigation Support**: All chunks support bidirectional linking  
✅ **Metadata Flexibility**: Type-specific metadata preserved while maintaining core structure

## Storage Implementation

The unified format is implemented in `data_detection_agent.py` at line 807-820:

```python
payload = {
    # Core unified fields
    "chunk_id": chunk["chunk_id"],
    "file_id": chunk["parent_file_id"],
    "file_path": chunk["file_path"],
    "file_name": chunk["file_name"],
    "chunk_index": chunk["chunk_index"],
    "chunk_type": chunk["chunk_type"],
    "content": chunk["content"],
    "description": chunk["description"],
    
    # Linking
    "previous_chunk_id": chunk.get("previous_chunk_id"),
    "next_chunk_id": chunk.get("next_chunk_id"),
    "total_chunks": chunk["total_chunks"],
    
    # Type-specific metadata (merged)
    **chunk["metadata"]
}
```

This ensures **100% unified format** across all chunk types in Qdrant.

