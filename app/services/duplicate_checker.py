"""
Duplicate detection service with similarity scoring and rule-based checks.
"""
from typing import Dict, Any, List
from app.db.chroma_client import ChromaDBClient
from app.services.embeddings import EmbeddingService


class DuplicateChecker:
    """Service for detecting duplicate claims using embeddings and rules."""
    
    def __init__(self, chroma_client: ChromaDBClient, embedding_service: EmbeddingService):
        """
        Initialize duplicate checker.
        
        Args:
            chroma_client: ChromaDB client instance
            embedding_service: Embedding service instance
        """
        self.chroma_client = chroma_client
        self.embedding_service = embedding_service
    
    def detect_duplicate(
        self,
        claim_text: str,
        metadata: Dict[str, Any],
        threshold_duplicate: float = 0.85,
        threshold_near_duplicate: float = 0.55  # Lowered from 0.65 to catch more similar claims
    ) -> Dict[str, Any]:
        """
        Detect duplicate claims using embedding similarity and rule-based checks.
        
        Algorithm:
        1. Generate embedding for new claim
        2. Query ChromaDB for top-5 similar claims
        3. Compute similarity score
           > 0.85 → "duplicate"
           > 0.55 → "near_duplicate"
           else → "unique"
        4. Apply rule-based checks:
           - amount match?
           - date match?
           - claim type match?
        
        Args:
            claim_text: Claim text to check
            metadata: Claim metadata dictionary
            threshold_duplicate: Threshold for duplicate classification (default: 0.85)
            threshold_near_duplicate: Threshold for near_duplicate classification (default: 0.55)
            
        Returns:
            Dictionary with detection results
        """
        # Step 1: Generate embedding
        embedding = self.embedding_service.generate_embedding(claim_text)
        
        # Step 2: Query ChromaDB for similar claims
        similar_claims = self.chroma_client.search_similar(
            query_embedding=embedding,
            top_k=5,
            min_score=0.0
        )
        
        # Step 3: Determine initial status based on highest similarity score
        highest_score = similar_claims[0]["similarity_score"] if similar_claims else 0.0
        
        if highest_score >= threshold_duplicate:
            status = "duplicate"
        elif highest_score >= threshold_near_duplicate:
            status = "near_duplicate"
        else:
            status = "unique"
        
        # Step 4: Apply rule-based checks to matched claims
        matched_claims = []
        best_rule_matches = None
        for claim in similar_claims:
            matched_claim = {
                "claim_id": claim["claim_id"],
                "similarity_score": claim["similarity_score"],
                "metadata": claim.get("metadata", {})
            }
            
            # Apply rule-based checks
            rule_matches = self._apply_rule_checks(metadata, claim.get("metadata", {}))
            matched_claim["rule_matches"] = rule_matches
            
            # Track best rule matches for boosting (use the claim with highest similarity score)
            if matched_claim["similarity_score"] == highest_score:
                best_rule_matches = rule_matches
            
            matched_claims.append(matched_claim)
        
        # Step 5: Apply rule-based boosting for borderline cases
        if status == "unique" and highest_score >= 0.50 and best_rule_matches:
            # Count rule matches
            rule_match_count = sum([
                best_rule_matches.get("date_match", False),
                best_rule_matches.get("claim_type_match", False),
                best_rule_matches.get("amount_match", False)
            ])
            
            # Boost to near_duplicate if 2+ rule matches and similarity >= 0.50
            if rule_match_count >= 2:
                status = "near_duplicate"
        elif status == "near_duplicate" and highest_score >= 0.75 and best_rule_matches:
            # Boost to duplicate if similarity >= 0.75 and all 3 rules match
            rule_match_count = sum([
                best_rule_matches.get("date_match", False),
                best_rule_matches.get("claim_type_match", False),
                best_rule_matches.get("amount_match", False)
            ])
            if rule_match_count >= 3:
                status = "duplicate"
        
        result = {
            "status": status,
            "similarity_score": highest_score,
            "matched_claims": matched_claims
        }
        
        return result
    
    def _apply_rule_checks(
        self,
        new_metadata: Dict[str, Any],
        existing_metadata: Dict[str, Any]
    ) -> Dict[str, bool]:
        """
        Apply rule-based checks to compare metadata.
        
        Args:
            new_metadata: Metadata of the new claim
            existing_metadata: Metadata of an existing claim
            
        Returns:
            Dictionary of rule match results
        """
        rule_matches = {
            "amount_match": False,
            "date_match": False,
            "claim_type_match": False
        }
        
        # Check amount match
        new_amount = new_metadata.get("amount")
        existing_amount = existing_metadata.get("amount")
        if new_amount is not None and existing_amount is not None:
            # Allow small floating point differences
            rule_matches["amount_match"] = abs(new_amount - existing_amount) < 0.01
        
        # Check date match
        new_date = new_metadata.get("date")
        existing_date = existing_metadata.get("date")
        if new_date and existing_date:
            # Normalize dates for comparison (simple string comparison)
            rule_matches["date_match"] = new_date == existing_date
        
        # Check claim type match
        new_type = new_metadata.get("claim_type")
        existing_type = existing_metadata.get("claim_type")
        if new_type and existing_type:
            rule_matches["claim_type_match"] = (
                new_type.lower().strip() == existing_type.lower().strip()
            )
        
        return rule_matches
