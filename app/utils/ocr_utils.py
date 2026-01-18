"""
OCR utilities for extracting text from images using pytesseract.
"""
import pytesseract
from PIL import Image
from typing import Optional
import io


def extract_text_from_image(image_path: str) -> str:
    """
    Extract text from an image file using OCR (pytesseract).
    
    Args:
        image_path: Path to the image file
        
    Returns:
        Extracted text as a string
    """
    try:
        image = Image.open(image_path)
        text = pytesseract.image_to_string(image)
        return text.strip()
    except Exception as e:
        raise ValueError(f"Error extracting text from image: {str(e)}")


def extract_text_from_image_bytes(image_bytes: bytes) -> str:
    """
    Extract text from image bytes using OCR (pytesseract).
    
    Args:
        image_bytes: Image file as bytes
        
    Returns:
        Extracted text as a string
    """
    try:
        image = Image.open(io.BytesIO(image_bytes))
        text = pytesseract.image_to_string(image)
        return text.strip()
    except Exception as e:
        raise ValueError(f"Error extracting text from image bytes: {str(e)}")
