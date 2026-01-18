"""
LangChain tools for duplicate claim detection agent.
"""
from langchain.tools import BaseTool
from typing import Optional, Type, Dict, Any
from pydantic import BaseModel, Field
import json
import uuid

from app.services.extractor import TextExtractor, MetadataExtractor
from app.services.embeddings import EmbeddingService
from app.services.duplicate_checker import DuplicateChecker
from app.db.chroma_client import ChromaDBClient
from app.db.sqlite_client import SQLiteClient


class TextExtractionToolInput(BaseModel):
    """Input schema for TextExtractionTool."""
    input_type: str = Field(description="Type of input: 'text', 'json', 'pdf', 'image'")
    content: str = Field(description="Text content or base64 encoded file content")
    file_bytes: Optional[bytes] = Field(None, description="Raw file bytes for PDF or image")


class MetadataExtractionToolInput(BaseModel):
    """Input schema for MetadataExtractionTool."""
    text: str = Field(description="Claim text to extract metadata from")


class EmbeddingToolInput(BaseModel):
    """Input schema for EmbeddingTool."""
    text: str = Field(description="Text to generate embedding for")


class VectorSearchToolInput(BaseModel):
    """Input schema for VectorSearchTool."""
    embedding: list = Field(description="Embedding vector to search with")
    top_k: int = Field(5, description="Number of top results to return")


class DecisionToolInput(BaseModel):
    """Input schema for DecisionTool."""
    similarity_scores: list = Field(description="List of similarity scores from vector search")
    metadata: Dict[str, Any] = Field(description="Metadata of the new claim")
    matched_claims: list = Field(description="List of matched claims with metadata")


class TextExtractionTool(BaseTool):
    """Tool for extracting text from various input types."""
    
    name = "text_extraction_tool"
    description = """Extract text from various input types:
    - 'text': Plain text input
    - 'json': JSON data (extracts text/claim/description/content fields)
    - 'pdf': PDF file (requires file_bytes)
    - 'image': Image file with OCR (requires file_bytes)
    
    Returns the extracted text as a string.
    """
    args_schema: Type[BaseModel] = TextExtractionToolInput
    
    def __init__(self):
        super().__init__()
        object.__setattr__(self, 'extractor', TextExtractor())
    
    def _run(self, input_type: str, content: str, file_bytes: Optional[bytes] = None) -> str:
        """Execute text extraction."""
        try:
            if input_type == "text":
                return self.extractor.extract_from_text(content)
            elif input_type == "json":
                data = json.loads(content) if isinstance(content, str) else content
                return self.extractor.extract_from_json(data)
            elif input_type == "pdf":
                if file_bytes is None:
                    raise ValueError("PDF extraction requires file_bytes")
                return self.extractor.extract_from_pdf(file_bytes)
            elif input_type == "image":
                if file_bytes is None:
                    raise ValueError("Image extraction requires file_bytes")
                return self.extractor.extract_from_image(file_bytes)
            else:
                raise ValueError(f"Unsupported input type: {input_type}")
        except Exception as e:
            return f"Error extracting text: {str(e)}"


class MetadataExtractionTool(BaseTool):
    """Tool for extracting metadata from claim text."""
    
    name = "metadata_extraction_tool"
    description = """Extract metadata from claim text using regex patterns.
    Extracts: date, amount, claim_type, name.
    Returns a JSON dictionary with extracted metadata fields.
    """
    args_schema: Type[BaseModel] = MetadataExtractionToolInput
    
    def __init__(self):
        super().__init__()
        object.__setattr__(self, 'extractor', MetadataExtractor())
    
    def _run(self, text: str) -> str:
        """Execute metadata extraction."""
        try:
            metadata = self.extractor.extract_metadata(text)
            return json.dumps(metadata, indent=2)
        except Exception as e:
            return f"Error extracting metadata: {str(e)}"


class EmbeddingTool(BaseTool):
    """Tool for generating text embeddings."""
    
    name = "embedding_tool"
    description = """Generate embedding vector for text using Sentence Transformers.
    Returns a JSON list of float values representing the embedding.
    """
    args_schema: Type[BaseModel] = EmbeddingToolInput
    
    def __init__(self, embedding_service: EmbeddingService):
        super().__init__()
        object.__setattr__(self, 'embedding_service', embedding_service)
    
    def _run(self, text: str) -> str:
        """Execute embedding generation."""
        try:
            embedding = self.embedding_service.generate_embedding(text)
            return json.dumps(embedding)
        except Exception as e:
            return f"Error generating embedding: {str(e)}"


class VectorSearchTool(BaseTool):
    """Tool for searching similar claims in vector database."""
    
    name = "vector_search_tool"
    description = """Search for similar claims in ChromaDB using embedding similarity.
    Returns a JSON list of similar claims with claim_id, similarity_score, and metadata.
    """
    args_schema: Type[BaseModel] = VectorSearchToolInput
    
    def __init__(self, chroma_client: ChromaDBClient):
        super().__init__()
        object.__setattr__(self, 'chroma_client', chroma_client)
    
    def _run(self, embedding: list, top_k: int = 5) -> str:
        """Execute vector search."""
        try:
            similar_claims = self.chroma_client.search_similar(
                query_embedding=embedding,
                top_k=top_k
            )
            return json.dumps(similar_claims, indent=2)
        except Exception as e:
            return f"Error searching vector database: {str(e)}"


class DecisionTool(BaseTool):
    """Tool for making duplicate detection decision."""
    
    name = "decision_tool"
    description = """Make duplicate detection decision based on similarity scores and rule-based checks.
    Applies thresholds: >0.85 duplicate, >0.65 near_duplicate, else unique.
    Also applies rule-based checks for amount, date, and claim_type matches.
    Returns a JSON dictionary with status, similarity_score, and matched_claims.
    """
    args_schema: Type[BaseModel] = DecisionToolInput
    
    def __init__(self, duplicate_checker: DuplicateChecker):
        super().__init__()
        object.__setattr__(self, 'duplicate_checker', duplicate_checker)
    
    def _run(
        self,
        similarity_scores: list,
        metadata: Dict[str, Any],
        matched_claims: list
    ) -> str:
        """Execute decision making."""
        try:
            # Determine highest similarity score
            highest_score = max([c.get("similarity_score", 0) for c in matched_claims]) if matched_claims else 0.0
            
            # Apply thresholds
            threshold_duplicate = 0.85
            threshold_near_duplicate = 0.65
            
            if highest_score >= threshold_duplicate:
                status = "duplicate"
            elif highest_score >= threshold_near_duplicate:
                status = "near_duplicate"
            else:
                status = "unique"
            
            # Apply rule-based checks
            for claim in matched_claims:
                rule_matches = self.duplicate_checker._apply_rule_checks(
                    metadata,
                    claim.get("metadata", {})
                )
                claim["rule_matches"] = rule_matches
            
            result = {
                "status": status,
                "similarity_score": highest_score,
                "matched_claims": matched_claims
            }
            
            return json.dumps(result, indent=2)
        except Exception as e:
            return f"Error making decision: {str(e)}"
