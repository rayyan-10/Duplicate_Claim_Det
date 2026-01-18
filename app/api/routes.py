"""
FastAPI routes for duplicate claim detection API.
"""
from fastapi import APIRouter, UploadFile, File, Form, HTTPException
from typing import Optional
import uuid
import json
import base64
from io import BytesIO

from app.agent.agent import ClaimDetectionAgent
from app.services.embeddings import EmbeddingService
from app.services.duplicate_checker import DuplicateChecker
from app.services.extractor import TextExtractor, MetadataExtractor
from app.db.chroma_client import ChromaDBClient
from app.db.sqlite_client import SQLiteClient
from app.utils.schema import ClaimResponse, ClaimDetail, SimilarClaimsResponse, SimilarClaim


router = APIRouter()


# Global instances (will be initialized in main.py)
agent: Optional[ClaimDetectionAgent] = None
chroma_client: Optional[ChromaDBClient] = None
sqlite_client: Optional[SQLiteClient] = None
embedding_service: Optional[EmbeddingService] = None
duplicate_checker: Optional[DuplicateChecker] = None


def initialize_services():
    """Initialize all service instances."""
    global agent, chroma_client, sqlite_client, embedding_service, duplicate_checker
    
    if agent is None:
        chroma_client = ChromaDBClient()
        sqlite_client = SQLiteClient()
        embedding_service = EmbeddingService()
        duplicate_checker = DuplicateChecker(chroma_client, embedding_service)
        agent = ClaimDetectionAgent(embedding_service, chroma_client, duplicate_checker)


@router.post("/submit_claim", response_model=ClaimResponse)
async def submit_claim(
    text: Optional[str] = Form(None),
    json_data: Optional[str] = Form(None),
    pdf_file: Optional[UploadFile] = File(None),
    image_file: Optional[UploadFile] = File(None),
    metadata: Optional[str] = Form(None)
):
    """
    Submit a claim for duplicate detection.
    Accepts: text, JSON, PDF, or image files.
    
    Returns:
        Claim ID and duplicate detection result
    """
    initialize_services()
    
    # Generate unique claim ID
    claim_id = str(uuid.uuid4())
    
    # Determine input type and extract content
    input_type = None
    content = None
    file_bytes = None
    
    if text:
        input_type = "text"
        content = text
    elif json_data:
        input_type = "json"
        content = json_data
    elif pdf_file:
        input_type = "pdf"
        file_bytes = await pdf_file.read()
        content = ""  # Content will be extracted from bytes
    elif image_file:
        input_type = "image"
        file_bytes = await image_file.read()
        content = ""  # Content will be extracted from bytes
    else:
        raise HTTPException(status_code=400, detail="No input provided. Please provide text, json_data, pdf_file, or image_file")
    
    # Process claim through agent
    result = agent.process_claim(
        input_type=input_type,
        content=content,
        file_bytes=file_bytes
    )
    
    if "error" in result:
        raise HTTPException(status_code=500, detail=result["error"])
    
    # Extract text and metadata for storage
    extracted_text = result.get("extracted_text", content)
    extracted_metadata = result.get("metadata", {})
    
    # Add user-provided metadata if available
    if metadata:
        try:
            user_metadata = json.loads(metadata)
            extracted_metadata.update(user_metadata)
        except:
            pass
    
    # Store claim in SQLite
    sqlite_client.insert_claim(
        claim_id=claim_id,
        text=extracted_text,
        metadata=extracted_metadata,
        detection_result=result
    )
    
    # Store embedding in ChromaDB
    embedding = embedding_service.generate_embedding(extracted_text)
    chroma_client.add_claim(
        claim_id=claim_id,
        embedding=embedding,
        text=extracted_text,
        metadata=extracted_metadata
    )
    
    # Prepare response
    response = ClaimResponse(
        claim_id=claim_id,
        status=result.get("status", "unique"),
        similarity_score=result.get("similarity_score", 0.0),
        matched_claims=result.get("matched_claims", []),
        message=f"Claim processed successfully. Status: {result.get('status', 'unique')}"
    )
    
    return response


@router.get("/claim/{claim_id}", response_model=ClaimDetail)
async def get_claim(claim_id: str):
    """
    Retrieve a claim by ID.
    
    Returns:
        Raw claim data, metadata, and detection result
    """
    initialize_services()
    
    claim = sqlite_client.get_claim(claim_id)
    
    if not claim:
        raise HTTPException(status_code=404, detail=f"Claim {claim_id} not found")
    
    return ClaimDetail(
        id=claim["id"],
        text=claim["text"],
        metadata_json=claim["metadata_json"],
        detection_result=claim["detection_result"],
        created_at=claim["created_at"]
    )


@router.get("/similar_claims/{claim_id}", response_model=SimilarClaimsResponse)
async def get_similar_claims(claim_id: str):
    """
    Get top similar claims for a given claim ID.
    
    Returns:
        List of similar claims with similarity scores
    """
    initialize_services()
    
    # Get claim from SQLite
    claim = sqlite_client.get_claim(claim_id)
    
    if not claim:
        raise HTTPException(status_code=404, detail=f"Claim {claim_id} not found")
    
    # Generate embedding for the claim
    embedding = embedding_service.generate_embedding(claim["text"])
    
    # Search for similar claims
    similar_claims_data = chroma_client.search_similar(
        query_embedding=embedding,
        top_k=5,
        min_score=0.0
    )
    
    # Filter out the claim itself
    similar_claims_data = [c for c in similar_claims_data if c["claim_id"] != claim_id]
    
    # Convert to response model
    similar_claims = [
        SimilarClaim(
            claim_id=claim_data["claim_id"],
            similarity_score=claim_data["similarity_score"],
            metadata=claim_data.get("metadata", {}),
            text=claim_data.get("text", "")
        )
        for claim_data in similar_claims_data
    ]
    
    return SimilarClaimsResponse(
        claim_id=claim_id,
        similar_claims=similar_claims
    )
