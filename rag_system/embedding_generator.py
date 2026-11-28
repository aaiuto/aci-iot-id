import json
import os
import threading
from pathlib import Path
from sentence_transformers import SentenceTransformer
import chromadb

# Paths are anchored to the project root (two levels up) so the build works
# from any CWD; all knowledge-base material lives in Datasets/.
ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "Datasets"


class EmbeddingGenerator:
    """Generates embeddings and manages the ChromaDB vector store."""

    def __init__(self, model_name='all-MiniLM-L6-v2', db_path='./vector_store',
                 collection_name='stix_knowledge_base'):
        """Args: model_name (sentence-transformer), db_path (Chroma directory),
        collection_name (default collection; NVD uses nvd_knowledge_base)."""
        print(f"Loading embedding model: {model_name}...")
        self.model = SentenceTransformer(model_name)
        print("Model loaded successfully.")

        # torch's MPS backend is not thread-safe: concurrent encodes can crash the
        # process, so serialize them while LLM stages stay parallel.
        self._encode_lock = threading.Lock()

        self.db_path = Path(db_path)
        self.db_path.mkdir(parents=True, exist_ok=True)

        self.client = chromadb.PersistentClient(path=str(self.db_path))
        self.collection = self.client.get_or_create_collection(name=collection_name)
        print(f"Connected to ChromaDB collection: {self.collection.name}")

    def get_collection(self, name):
        """Get (or create) a named collection in the same database."""
        return self.client.get_or_create_collection(name=name)

    def generate_embeddings(self, text_list):
        """Encode strings, serializing across threads (torch MPS is not thread-safe)."""
        with self._encode_lock:
            return self.model.encode(text_list)

    def add_chunks_to_collection(self, chunks_file_path, collection_name=None):
        """Embed chunks from a JSON file into ChromaDB (default collection if unnamed)."""
        coll = self.get_collection(collection_name) if collection_name else self.collection
        print(f"Reading chunks from: {chunks_file_path}")
        try:
            with open(chunks_file_path, 'r', encoding='utf-8') as f:
                chunks = json.load(f)
        except Exception as e:
            print(f"Error reading chunks file: {e}")
            return

        if not chunks:
            print("No chunks found to process.")
            return

        print(f"Found {len(chunks)} chunks. Generating embeddings...")
        
        ids = [c['id'] for c in chunks]
        metadatas = []
        texts = []

        for chunk in chunks:
            # Metadata is used for filtering during retrieval.
            metadata = {
                "name": chunk.get("name", ""),
                "source_type": chunk.get("source_type", "STIX_DATA"),
            }
            # Store tactics as a comma-separated string for easy filtering.
            if "tactics" in chunk and isinstance(chunk["tactics"], list):
                metadata["tactics"] = ", ".join(chunk["tactics"])
            
            metadatas.append(metadata)
            texts.append(chunk["content"])

        print("Generating embeddings for all chunks...")
        embeddings = self.generate_embeddings(texts)

        # Chroma rejects add() batches above ~5.5k records — batch the insert.
        print(f"Adding embeddings to ChromaDB collection: {coll.name}...")
        batch = 5000
        for i in range(0, len(ids), batch):
            coll.add(
                ids=ids[i:i + batch],
                embeddings=embeddings[i:i + batch].tolist(),
                metadatas=metadatas[i:i + batch],
                documents=texts[i:i + batch]
            )
        print(f"Successfully added {len(ids)} chunks to the vector store.")

    def query_collection(self, query_text, n_results=5, collection_name=None):
        """Semantic search in the named collection (default: the constructor's)."""
        coll = self.get_collection(collection_name) if collection_name else self.collection
        print(f"Querying {coll.name} for: '{query_text}'")
        query_embedding = self.generate_embeddings([query_text])[0]
        
        results = coll.query(
            query_embeddings=[query_embedding.tolist()],
            n_results=n_results
        )
        return results

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Embed a chunk file into a Chroma collection.")
    parser.add_argument("--chunks", default=str(DATA / "rag_data" / "chunks" / "stix_chunks.json"),
                        help="Chunk JSON file to embed.")
    parser.add_argument("--db-path", default=str(DATA / "rag_data" / "vector_store"),
                        help="ChromaDB persistent-client directory.")
    parser.add_argument("--collection", default="stix_knowledge_base",
                        help="Collection name (NVD build: nvd_knowledge_base).")
    parser.add_argument("--model", default="all-MiniLM-L6-v2")
    a = parser.parse_args()

    generator = EmbeddingGenerator(model_name=a.model, db_path=a.db_path,
                                   collection_name=a.collection)

    generator.add_chunks_to_collection(a.chunks)

    print("\n--- Testing RAG Retrieval ---")
    test_query = "credential brute force techniques"
    print(f"Test Query: {test_query}")
    
    results = generator.query_collection(test_query, n_results=3)
    
    print("\nSearch Results:")
    for i in range(len(results['ids'][0])):
        print(f"Result {i+1}:")
        print(f"  ID: {results['ids'][0][i]}")
        print(f"  Name: {results['metadatas'][0][i]['name']}")
        print(f"  Content: {results['documents'][0][i]}")
        print("-" * 20)

