"""
Text and metadata extraction service.
"""
import json
import re
from typing import Dict, Any, Optional
from datetime import datetime
from app.utils.pdf_utils import extract_text_from_pdf_bytes
from app.utils.ocr_utils import extract_text_from_image_bytes
from app.utils.schema import ClaimMetadata


class TextExtractor:
    """Service for extracting text from various input types."""
    
    @staticmethod
    def extract_from_text(text: str) -> str:
        """Extract text from plain text input."""
        return text.strip()
    
    @staticmethod
    def extract_from_json(data: Dict[str, Any]) -> str:
        """
        Extract text from JSON data.
        Looks for 'text', 'claim', 'description', or 'content' fields.
        """
        text_fields = ["text", "claim", "description", "content", "claim_text"]
        
        for field in text_fields:
            if field in data and isinstance(data[field], str):
                return data[field].strip()
        
        # If no direct text field, convert entire JSON to string
        return json.dumps(data, indent=2)
    
    @staticmethod
    def extract_from_pdf(pdf_bytes: bytes) -> str:
        """Extract text from PDF bytes."""
        return extract_text_from_pdf_bytes(pdf_bytes)
    
    @staticmethod
    def extract_from_image(image_bytes: bytes) -> str:
        """Extract text from image bytes using OCR."""
        return extract_text_from_image_bytes(image_bytes)


class MetadataExtractor:
    """Service for extracting metadata from claim text using regex patterns."""
    
    # Regex patterns for extracting metadata
    DATE_PATTERNS = [
        r'\d{4}-\d{2}-\d{2}',  # YYYY-MM-DD
        r'\d{2}/\d{2}/\d{4}',  # MM/DD/YYYY
        r'\d{2}-\d{2}-\d{4}',  # MM-DD-YYYY
        r'\d{1,2}/\d{1,2}/\d{4}',  # M/D/YYYY
        r'(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*\s+\d{1,2},?\s+\d{4}',  # Month DD, YYYY
    ]
    
    AMOUNT_PATTERNS = [
        r'\$[\d,]+\.?\d*',  # $1,234.56
        r'\d+\.\d{2}',  # 1234.56
        r'amount[:\s]+[\$]?[\d,]+\.?\d*',  # amount: $1234.56
    ]
    
    CLAIM_TYPE_PATTERNS = [
        r'(?:claim\s+type|type\s+of\s+claim)[:\s]+([a-z\s]+)',
        r'(?:category|classification)[:\s]+([a-z\s]+)',
    ]
    
    NAME_PATTERNS = [
        r'(?:name|claimant|patient|insured)[:\s]+([A-Z][a-z]+(?:\s+[A-Z][a-z]+)+)',
        r'([A-Z][a-z]+\s+[A-Z][a-z]+)',  # Simple name pattern
    ]
    
    CLAIM_NUMBER_PATTERNS = [
        r'#?([A-Z]+-\d{4}-\d{3,})',  # AUTO-2024-001, POL-2024-123
        r'claim\s+#?([A-Z]+-\d{4}-\d+)',  # claim #AUTO-2024-001
        r'claim\s+number[:\s]+#?([A-Z]+-\d+[-]?\d*)',  # claim number: AUTO-2024-001
        r'policy\s+number[:\s]+#?([A-Z]+-\d+)',  # policy number: AUTO-123
    ]
    
    @staticmethod
    def extract_date(text: str) -> Optional[str]:
        """Extract date from text."""
        for pattern in MetadataExtractor.DATE_PATTERNS:
            match = re.search(pattern, text, re.IGNORECASE)
            if match:
                return match.group(0)
        return None
    
    @staticmethod
    def extract_amount(text: str) -> Optional[float]:
        """Extract amount from text."""
        for pattern in MetadataExtractor.AMOUNT_PATTERNS:
            match = re.search(pattern, text, re.IGNORECASE)
            if match:
                amount_str = match.group(0)
                # Clean the amount string
                amount_str = re.sub(r'[^\d.]', '', amount_str)
                try:
                    return float(amount_str)
                except ValueError:
                    continue
        return None
    
    @staticmethod
    def extract_claim_type(text: str) -> Optional[str]:
        """Extract claim type from text."""
        for pattern in MetadataExtractor.CLAIM_TYPE_PATTERNS:
            match = re.search(pattern, text, re.IGNORECASE)
            if match:
                return match.group(1).strip()
        return None
    
    @staticmethod
    def extract_name(text: str) -> Optional[str]:
        """Extract name from text."""
        for pattern in MetadataExtractor.NAME_PATTERNS:
            match = re.search(pattern, text)
            if match:
                return match.group(1).strip()
        return None
    
    @staticmethod
    def extract_claim_number(text: str) -> Optional[str]:
        """Extract claim number from text (e.g., AUTO-2024-001, POL-12345)."""
        for pattern in MetadataExtractor.CLAIM_NUMBER_PATTERNS:
            match = re.search(pattern, text, re.IGNORECASE)
            if match:
                return match.group(1).strip().upper()  # Normalize to uppercase
        return None
    
    @staticmethod
    def extract_metadata(text: str) -> Dict[str, Any]:
        """
        Extract all metadata from claim text.
        
        Args:
            text: Claim text
            
        Returns:
            Dictionary with extracted metadata
        """
        metadata = ClaimMetadata(
            date=MetadataExtractor.extract_date(text),
            amount=MetadataExtractor.extract_amount(text),
            claim_type=MetadataExtractor.extract_claim_type(text),
            name=MetadataExtractor.extract_name(text),
            claim_number=MetadataExtractor.extract_claim_number(text),
            raw_metadata={}
        )
        
        return metadata.model_dump(exclude_none=True)
