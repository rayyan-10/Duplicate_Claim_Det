# Streamlit UI Guide

## Running the Streamlit Application

### Installation

1. Install dependencies (if not already installed):
```bash
pip install streamlit>=1.28.0
```

Or install all requirements:
```bash
pip install -r requirements.txt
```

### Running the App

Start the Streamlit application:
```bash
streamlit run streamlit_app.py
```

The app will automatically open in your browser at `http://localhost:8501`

## Features

### 1. User Authentication
- **New User**: Register with your name, receive a 4-digit PIN
- **Existing User**: Login with your 4-digit PIN
- PIN-based authentication for secure claim tracking

### 2. Claim Input Methods

#### Text Input
- Direct text entry in a text area
- Supports multi-line claim descriptions

#### File Upload
Supported file types:
- **Text Files** (.txt) - Plain text claims
- **PDF Files** (.pdf) - Extracts text using PDF parsing
- **Images** (.png, .jpg, .jpeg) - OCR for text extraction
- **JSON Files** (.json) - Structured claim data

### 3. Results Display

The UI displays:
- **Status Badge**: Color-coded result (UNIQUE, NEAR DUPLICATE, DUPLICATE)
- **Similarity Score**: Numerical similarity (0.0 - 1.0)
- **Claim ID**: Unique identifier for the claim
- **Matched Claims**: Detailed information about similar claims found
- **Rule Matches**: Shows which rules matched (date, amount, claim type, etc.)
- **Extracted Metadata**: Automatically extracted information from the claim

### 4. Professional UI Elements

- Clean, modern interface
- Color-coded status indicators
- Expandable sections for detailed information
- Progress indicators during processing
- Error handling with helpful messages

## Usage Flow

1. **Authenticate**: Register as new user or login with PIN
2. **Choose Input Method**: Text input or file upload
3. **Submit Claim**: Click "Detect Duplicates" button
4. **View Results**: Detailed results displayed with all information

## Notes

- All claims are automatically stored in the database
- User-specific duplicate detection (same claim from different users = unique)
- Edge cases handled: claim numbers, amounts, dates, user context
