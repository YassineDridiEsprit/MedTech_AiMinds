"""
Reset Qdrant Collection and Long-term Memory Database
This script clears all data from:
1. Qdrant vector database collection
2. SQLite long-term memory database
"""

import sqlite3
from pathlib import Path
from qdrant_client import QdrantClient
import time


def reset_qdrant_collection(
    collection_name: str = "medtech_chunks",
    qdrant_host: str = "localhost",
    qdrant_port: int = 6333
):
    """Reset Qdrant collection by deleting and recreating it"""
    print(f"[RESET] Resetting Qdrant collection '{collection_name}'...")
    
    try:
        # Connect to Qdrant with timeout
        print(f"  Connecting to Qdrant at {qdrant_host}:{qdrant_port}...")
        client = QdrantClient(host=qdrant_host, port=qdrant_port, timeout=10.0)
        
        # Check if collection exists
        print(f"  Checking collections...")
        collections = client.get_collections().collections
        collection_names = [col.name for col in collections]
        
        if collection_name in collection_names:
            # Get collection info before deletion
            collection_info = client.get_collection(collection_name)
            point_count = collection_info.points_count
            dimension = collection_info.config.params.vectors.size
            
            print(f"  Found collection with {point_count} points (dimension: {dimension})")
            
            # Delete collection
            print(f"  Deleting collection...")
            client.delete_collection(collection_name)
            print(f"  [OK] Deleted collection '{collection_name}'")
            
            # Wait a moment for deletion to complete
            time.sleep(0.5)
            
            # Recreate collection with same dimension
            print(f"  Recreating empty collection...")
            from qdrant_client.models import Distance, VectorParams
            client.create_collection(
                collection_name=collection_name,
                vectors_config=VectorParams(
                    size=dimension,
                    distance=Distance.COSINE
                )
            )
            print(f"  [OK] Recreated empty collection '{collection_name}' (dimension: {dimension})")
        else:
            print(f"  [WARN] Collection '{collection_name}' does not exist")
            print(f"  [OK] Nothing to reset")
            
    except Exception as e:
        print(f"  [ERROR] Error resetting Qdrant collection: {e}")
        print(f"  [INFO] You can manually delete the collection using:")
        print(f"         curl -X DELETE http://{qdrant_host}:{qdrant_port}/collections/{collection_name}")
        raise


def reset_long_term_memory_db(db_path: str = "long_term_memory.db"):
    """Reset SQLite long-term memory database"""
    print(f"[RESET] Resetting long-term memory database '{db_path}'...")
    
    try:
        db_file = Path(db_path)
        
        if not db_file.exists():
            print(f"  ⚠️  Database file '{db_path}' does not exist")
            print(f"  ✅ Nothing to reset")
            return
        
        # Connect and get counts
        conn = sqlite3.connect(db_path)
        cursor = conn.cursor()
        
        # Count conversations
        cursor.execute("SELECT COUNT(*) FROM conversations")
        conv_count = cursor.fetchone()[0]
        
        # Count summaries
        cursor.execute("SELECT COUNT(*) FROM memory_summaries")
        summary_count = cursor.fetchone()[0]
        
        print(f"  Found {conv_count} conversations and {summary_count} summaries")
        
        # Delete all data
        cursor.execute("DELETE FROM conversations")
        cursor.execute("DELETE FROM memory_summaries")
        conn.commit()
        conn.close()
        
        print(f"  [OK] Cleared all data from database")
        print(f"  [OK] Database structure preserved (ready for new data)")
        
    except sqlite3.OperationalError as e:
        if "no such table" in str(e).lower():
            print(f"  [WARN] Database tables do not exist (database may be empty or corrupted)")
            print(f"  [OK] Nothing to reset")
        else:
            raise
    except Exception as e:
        print(f"  [ERROR] Error resetting database: {e}")
        raise


def main():
    """Main function to reset both databases"""
    print("=" * 60)
    print("[RESET] Resetting Databases")
    print("=" * 60)
    print()
    
    # Reset Qdrant
    try:
        reset_qdrant_collection()
    except Exception as e:
        print(f"\n[ERROR] Failed to reset Qdrant: {e}")
        print("   Make sure Qdrant is running: docker run -p 6333:6333 qdrant/qdrant")
        return
    
    print()
    
    # Reset SQLite
    try:
        reset_long_term_memory_db()
    except Exception as e:
        print(f"\n[ERROR] Failed to reset long-term memory database: {e}")
        return
    
    print()
    print("=" * 60)
    print("[OK] Reset Complete!")
    print("=" * 60)
    print()
    print("Next steps:")
    print("  1. Run the data detection agent to re-process files")
    print("  2. Start asking questions - memory will rebuild over time")


if __name__ == "__main__":
    main()

