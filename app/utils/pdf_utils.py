"""
PDF text extraction utilities using pdfplumber.
"""
import pdfplumber
from typing import Optional


def extract_text_from_pdf(file_path: str) -> str:
    """
    Extract text from a PDF file using pdfplumber.
    
    Args:
        file_path: Path to the PDF file
        
    Returns:
        Extracted text as a string
    """
    text_content = []
    
    try:
        with pdfplumber.open(file_path) as pdf:
            for page in pdf.pages:
                page_text = page.extract_text()
                if page_text:
                    text_content.append(page_text)
    except Exception as e:
        raise ValueError(f"Error extracting text from PDF: {str(e)}")
    
    return "\n".join(text_content)


def extract_text_from_pdf_bytes(pdf_bytes: bytes) -> str:
    """
    Extract text from PDF bytes using pdfplumber.
    
    Args:
        pdf_bytes: PDF file as bytes
        
    Returns:
        Extracted text as a string
    """
    import io
    
    text_content = []
    
    try:
        with pdfplumber.open(io.BytesIO(pdf_bytes)) as pdf:
            for page in pdf.pages:
                page_text = page.extract_text()
                if page_text:
                    text_content.append(page_text)
    except Exception as e:
        raise ValueError(f"Error extracting text from PDF bytes: {str(e)}")
    
    return "\n".join(text_content)
