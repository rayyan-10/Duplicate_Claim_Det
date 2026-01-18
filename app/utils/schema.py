"""
Schema definitions for claim data structures and API requests/responses.
"""
from datetime import datetime
from typing import Optional, List, Dict, Any
from pydantic import BaseModel, Field


class ClaimSubmission(BaseModel):
    """Request model for claim submission."""
    text: Optional[str] = Field(None, description="Raw text claim")
    metadata: Optional[Dict[str, Any]] = Field(None, description="Additional metadata")


class ClaimResponse(BaseModel):
    """Response model for claim submission."""
    claim_id: str = Field(..., description="Unique claim identifier")
    status: str = Field(..., description="duplicate | near_duplicate | unique")
    similarity_score: float = Field(..., description="Highest similarity score")
    matched_claims: List[Dict[str, Any]] = Field(default_factory=list, description="List of similar claims")
    message: str = Field(..., description="Status message")


class ClaimDetail(BaseModel):
    """Detailed claim information."""
    id: str
    text: str
    metadata_json: Dict[str, Any]
    detection_result: Dict[str, Any]
    created_at: datetime


class SimilarClaim(BaseModel):
    """Similar claim model."""
    claim_id: str
    similarity_score: float
    metadata: Dict[str, Any]
    text: str


class SimilarClaimsResponse(BaseModel):
    """Response model for similar claims."""
    claim_id: str
    similar_claims: List[SimilarClaim] = Field(default_factory=list)


class ClaimMetadata(BaseModel):
    """Extracted metadata from claim."""
    date: Optional[str] = None
    amount: Optional[float] = None
    claim_type: Optional[str] = None
    name: Optional[str] = None
    claim_number: Optional[str] = None
    raw_metadata: Dict[str, Any] = Field(default_factory=dict)
