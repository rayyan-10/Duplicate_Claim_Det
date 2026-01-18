"""
ChromaDB client for vector storage and similarity search.
"""
import chromadb
from chromadb.config import Settings
from typing import List, Dict, Any, Optional
import uuid
import os
import json


class ChromaDBClient:
    """ChromaDB client for embedding storage and similarity search."""
    
    def __init__(self, persist_directory: str = "./chroma_db"):
        """
        Initialize ChromaDB client.
        
        Args:
            persist_directory: Directory to persist ChromaDB data
        """
        os.makedirs(persist_directory, exist_ok=True)
        
        self.client = chromadb.PersistentClient(
            path=persist_directory,
            settings=Settings(anonymized_telemetry=False)
        )
        
        # Create or get collection
        self.collection = self.client.get_or_create_collection(
            name="claims",
            metadata={"description": "Claims embeddings for duplicate detection"}
        )
    
    @staticmethod
    def _sanitize_metadata(metadata: Dict[str, Any]) -> Dict[str, Any]:
        """
        Sanitize metadata to only include primitive types (str, int, float, bool).
        Converts nested dicts/lists to JSON strings.
        
        Args:
            metadata: Metadata dictionary that may contain nested structures
            
        Returns:
            Sanitized metadata dictionary with only primitive types
        """
        sanitized = {}
        for key, value in metadata.items():
            if value is None:
                continue  # Skip None values
            elif isinstance(value, (str, int, float, bool)):
                sanitized[key] = value
            elif isinstance(value, (dict, list)):
                # Convert nested structures to JSON strings
                sanitized[key] = json.dumps(value)
            else:
                # Convert other types to string
                sanitized[key] = str(value)
        return sanitized
    
    def add_claim(
        self,
        claim_id: str,
        embedding: List[float],
        text: str,
        metadata: Optional[Dict[str, Any]] = None
    ):
        """
        Add a claim embedding to ChromaDB.
        
        Args:
            claim_id: Unique claim identifier
            embedding: Vector embedding of the claim text
            text: Raw claim text
            metadata: Optional metadata dictionary
        """
        # Merge base metadata with provided metadata
        base_metadata = {
            "claim_id": claim_id,
            "text": text,
        }
        all_metadata = {**base_metadata, **(metadata or {})}
        
        # Sanitize metadata to ensure only primitive types for ChromaDB
        doc_metadata = self._sanitize_metadata(all_metadata)
        
        self.collection.add(
            ids=[claim_id],
            embeddings=[embedding],
            documents=[text],
            metadatas=[doc_metadata]
        )
    
    def search_similar(
        self,
        query_embedding: List[float],
        top_k: int = 5,
        min_score: float = 0.0,
        user_id: Optional[str] = None
    ) -> List[Dict[str, Any]]:
        """
        Search for similar claims using embedding similarity.
        
        Args:
            query_embedding: Query embedding vector
            top_k: Number of top results to return
            min_score: Minimum similarity score threshold
            
        Returns:
            List of similar claims with metadata
        """
        results = self.collection.query(
            query_embeddings=[query_embedding],
            n_results=top_k
        )
        
        similar_claims = []
        
        if results["ids"] and len(results["ids"][0]) > 0:
            ids = results["ids"][0]
            distances = results["distances"][0]
            metadatas = results["metadatas"][0]
            documents = results["documents"][0]
            
            for idx, claim_id in enumerate(ids):
                # ChromaDB returns distances (lower is better), convert to similarity score
                distance = distances[idx]
                similarity_score = 1 - distance  # Convert distance to similarity
                
                if similarity_score >= min_score:
                    claim_metadata = metadatas[idx] if metadatas else {}
                    
                    # Filter by user_id if provided (same user's claims only)
                    if user_id:
                        claim_user_id = claim_metadata.get("user_id")
                        # Handle both string and JSON string metadata
                        if isinstance(claim_user_id, str) and claim_user_id.startswith('{'):
                            import json
                            try:
                                claim_user_id = json.loads(claim_user_id).get("user_id")
                            except:
                                claim_user_id = None
                        
                        if claim_user_id != user_id:
                            continue  # Skip claims from different users
                    
                    similar_claims.append({
                        "claim_id": claim_id,
                        "similarity_score": round(similarity_score, 4),
                        "metadata": claim_metadata,
                        "text": documents[idx] if documents else ""
                    })
        
        return similar_claims
    
    def delete_claim(self, claim_id: str):
        """
        Delete a claim from ChromaDB.
        
        Args:
            claim_id: Claim identifier to delete
        """
        try:
            self.collection.delete(ids=[claim_id])
        except Exception as e:
            print(f"Error deleting claim {claim_id}: {str(e)}")
    
    def get_collection_size(self) -> int:
        """
        Get the number of claims in the collection.
        
        Returns:
            Number of claims in collection
        """
        return self.collection.count()
