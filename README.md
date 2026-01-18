# Duplicate Claim Detection Agent

A production-ready duplicate claim detection system using LangChain for tool orchestration, ChromaDB for vector similarity search, and FastAPI for the REST API.

## Overview

This system automatically detects duplicate or near-duplicate insurance claims by:
1. Extracting text from multiple input formats (text, JSON, PDF, images)
2. Generating semantic embeddings using Sentence Transformers
3. Searching for similar claims in a vector database
4. Applying rule-based checks and similarity thresholds
5. Classifying claims as `duplicate`, `near_duplicate`, or `unique`

## Architecture

```
┌─────────────────┐
│  FastAPI API    │
│   Endpoints     │
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│ LangChain Agent │
│  (Orchestrator) │
└────────┬────────┘
         │
    ┌────┴────┬──────────┬───────────┬──────────┐
    ▼         ▼          ▼           ▼          ▼
┌────────┐ ┌────────┐ ┌────────┐ ┌────────┐ ┌────────┐
│ Text   │ │Metadata│ │Embedding│ │Vector  │ │Decision│
│Extract │ │Extract │ │  Tool   │ │Search  │ │  Tool  │
│ Tool   │ │ Tool   │ │         │ │ Tool   │ │        │
└────┬───┘ └───┬────┘ └────┬────┘ └───┬────┘ └───┬────┘
     │         │           │          │          │
     │         │           │          │          │
     ▼         ▼           ▼          ▼          ▼
┌──────────────────────────────────────────────────┐
│              Services Layer                       │
│  - TextExtractor                                 │
│  - MetadataExtractor                             │
│  - EmbeddingService                              │
│  - DuplicateChecker                              │
└───────────────┬──────────────────────────────────┘
                │
    ┌───────────┴───────────┐
    ▼                       ▼
┌──────────┐         ┌──────────┐
│ ChromaDB │         │ SQLite   │
│ (Vector) │         │(Metadata)│
└──────────┘         └──────────┘
```

## Features

- **Multi-format Input**: Accepts text, JSON, PDF, and image files
- **LangChain Agent**: Automated tool orchestration for detection workflow
- **Vector Similarity Search**: ChromaDB for fast semantic similarity matching
- **Rule-based Checks**: Metadata matching (amount, date, claim type)
- **Structured Storage**: SQLite for claim metadata and results
- **RESTful API**: FastAPI with automatic documentation
- **Fully Local**: No paid APIs or external services required

## Project Structure

```
project/
│── app/
│   ├── main.py                    # FastAPI application
│   ├── api/
│   │   └── routes.py              # API endpoints
│   ├── agent/
│   │   ├── agent.py               # LangChain agent
│   │   └── tools.py               # LangChain tools
│   ├── services/
│   │   ├── extractor.py           # Text & metadata extraction
│   │   ├── embeddings.py          # Embedding generation
│   │   └── duplicate_checker.py   # Duplicate detection logic
│   ├── db/
│   │   ├── chroma_client.py       # ChromaDB client
│   │   └── sqlite_client.py       # SQLite client
│   └── utils/
│       ├── pdf_utils.py           # PDF extraction
│       ├── ocr_utils.py           # OCR utilities
│       └── schema.py              # Pydantic models
├── requirements.txt               # Python dependencies
└── README.md                      # This file
```

## Installation

### Prerequisites

- Python 3.8+
- Tesseract OCR (for image OCR)

### Install Tesseract

**Windows:**
```bash
# Download from: https://github.com/UB-Mannheim/tesseract/wiki
# Or use chocolatey:
choco install tesseract
```

**Linux:**
```bash
sudo apt-get install tesseract-ocr
```

**macOS:**
```bash
brew install tesseract
```

### Setup Python Environment

```bash
# Create virtual environment
python -m venv venv

# Activate virtual environment
# Windows:
venv\Scripts\activate
# Linux/macOS:
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

## Usage

### Start the API Server

```bash
uvicorn app.main:app --reload
```

The API will be available at `http://localhost:8000`

### API Documentation

Interactive API documentation:
- Swagger UI: `http://localhost:8000/docs`
- ReDoc: `http://localhost:8000/redoc`

## API Endpoints

### 1. Submit Claim

**POST** `/api/submit_claim`

Submit a claim for duplicate detection. Accepts multiple input formats.

**Request Form Data:**
- `text` (optional): Plain text claim
- `json_data` (optional): JSON string with claim data
- `pdf_file` (optional): PDF file upload
- `image_file` (optional): Image file upload
- `metadata` (optional): Additional metadata as JSON string

**Response:**
```json
{
  "claim_id": "uuid-string",
  "status": "duplicate | near_duplicate | unique",
  "similarity_score": 0.85,
  "matched_claims": [
    {
      "claim_id": "other-claim-id",
      "similarity_score": 0.85,
      "metadata": {...},
      "rule_matches": {
        "amount_match": true,
        "date_match": false,
        "claim_type_match": true
      }
    }
  ],
  "message": "Claim processed successfully. Status: duplicate"
}
```

**Example:**
```bash
# Submit text claim
curl -X POST "http://localhost:8000/api/submit_claim" \
  -F "text=Medical claim for $5000 on 2024-01-15"

# Submit PDF
curl -X POST "http://localhost:8000/api/submit_claim" \
  -F "pdf_file=@claim.pdf"

# Submit image
curl -X POST "http://localhost:8000/api/submit_claim" \
  -F "image_file=@claim_image.jpg"
```

### 2. Get Claim

**GET** `/api/claim/{claim_id}`

Retrieve a claim by ID with full details.

**Response:**
```json
{
  "id": "claim-id",
  "text": "Claim text...",
  "metadata_json": {
    "date": "2024-01-15",
    "amount": 5000.0,
    "claim_type": "medical",
    "name": "John Doe"
  },
  "detection_result": {
    "status": "duplicate",
    "similarity_score": 0.85,
    "matched_claims": [...]
  },
  "created_at": "2024-01-15T10:30:00"
}
```

### 3. Get Similar Claims

**GET** `/api/similar_claims/{claim_id}`

Get top 5 similar claims for a given claim ID.

**Response:**
```json
{
  "claim_id": "claim-id",
  "similar_claims": [
    {
      "claim_id": "similar-claim-id",
      "similarity_score": 0.87,
      "metadata": {...},
      "text": "Similar claim text..."
    }
  ]
}
```

## LangChain Agent Workflow

The LangChain agent orchestrates the following tools in sequence:

1. **TextExtractionTool**: Extracts text from various input formats
   - Plain text → direct extraction
   - JSON → extracts text/claim/description/content fields
   - PDF → uses pdfplumber
   - Image → uses pytesseract OCR

2. **MetadataExtractionTool**: Extracts structured metadata using regex
   - Date patterns (YYYY-MM-DD, MM/DD/YYYY, etc.)
   - Amount patterns ($1,234.56)
   - Claim type patterns
   - Name patterns

3. **EmbeddingTool**: Generates semantic embeddings
   - Uses Sentence Transformers (all-MiniLM-L6-v2)
   - Returns 384-dimensional vector

4. **VectorSearchTool**: Searches for similar claims
   - Queries ChromaDB with embedding
   - Returns top-5 most similar claims with scores

5. **DecisionTool**: Makes final classification
   - Applies similarity thresholds:
     - `> 0.85` → duplicate
     - `> 0.65` → near_duplicate
     - `else` → unique
   - Applies rule-based checks for metadata matching

## Duplicate Detection Logic

The system uses a two-stage detection approach:

### 1. Semantic Similarity (Primary)

```python
similarity_score = cosine_similarity(new_claim_embedding, existing_claim_embedding)

if similarity_score > 0.85:
    status = "duplicate"
elif similarity_score > 0.65:
    status = "near_duplicate"
else:
    status = "unique"
```

### 2. Rule-based Checks (Secondary)

After finding similar claims, the system applies rule-based checks:

- **Amount Match**: Compares claim amounts (allows 0.01 tolerance)
- **Date Match**: Compares claim dates (exact string match)
- **Claim Type Match**: Compares claim types (case-insensitive)

These checks are included in the response but don't override the similarity-based classification.

## Configuration

### Similarity Thresholds

Default thresholds can be modified in `app/services/duplicate_checker.py`:

```python
threshold_duplicate = 0.85      # Claims with similarity > 0.85 are duplicates
threshold_near_duplicate = 0.65  # Claims with similarity > 0.65 are near-duplicates
```

### Embedding Model

The default model is `all-MiniLM-L6-v2` (384 dimensions). To use a different model, update `app/services/embeddings.py`:

```python
self.model = SentenceTransformer("model-name")
```

### Database Paths

- ChromaDB: `./chroma_db` (modify in `app/db/chroma_client.py`)
- SQLite: `claims.db` (modify in `app/db/sqlite_client.py`)

## Tool Descriptions

### TextExtractionTool
- **Purpose**: Extract text from various input formats
- **Input**: Input type, content, optional file bytes
- **Output**: Extracted text string
- **Supported**: text, JSON, PDF, images

### MetadataExtractionTool
- **Purpose**: Extract structured metadata from claim text
- **Input**: Claim text
- **Output**: JSON with date, amount, claim_type, name
- **Method**: Regex pattern matching

### EmbeddingTool
- **Purpose**: Generate semantic embedding vector
- **Input**: Text string
- **Output**: 384-dimensional embedding vector
- **Model**: Sentence Transformers (all-MiniLM-L6-v2)

### VectorSearchTool
- **Purpose**: Find similar claims in vector database
- **Input**: Embedding vector, top_k
- **Output**: List of similar claims with scores
- **Database**: ChromaDB

### DecisionTool
- **Purpose**: Classify claim as duplicate/near-duplicate/unique
- **Input**: Similarity scores, metadata, matched claims
- **Output**: Classification with matched claims and rule checks
- **Logic**: Threshold-based + rule-based

## Example Workflows

### Example 1: Text Claim Submission

```python
import requests

response = requests.post(
    "http://localhost:8000/api/submit_claim",
    data={"text": "Medical insurance claim for $5000 dated 2024-01-15, type: hospitalization, patient: John Doe"}
)

result = response.json()
print(f"Status: {result['status']}")
print(f"Similarity: {result['similarity_score']}")
```

### Example 2: PDF Claim Submission

```python
with open("claim.pdf", "rb") as f:
    files = {"pdf_file": f}
    response = requests.post(
        "http://localhost:8000/api/submit_claim",
        files=files
    )
```

### Example 3: Retrieve Similar Claims

```python
claim_id = "your-claim-id"
response = requests.get(f"http://localhost:8000/api/similar_claims/{claim_id}")
similar = response.json()

for claim in similar["similar_claims"]:
    print(f"Claim ID: {claim['claim_id']}, Score: {claim['similarity_score']}")
```

## Dependencies

- **FastAPI**: Modern web framework for building APIs
- **LangChain**: Framework for building LLM applications
- **ChromaDB**: Vector database for similarity search
- **Sentence Transformers**: Semantic embeddings
- **pdfplumber**: PDF text extraction
- **pytesseract**: OCR for image text extraction
- **SQLAlchemy**: SQL toolkit (used via SQLite)
- **Pydantic**: Data validation

## Performance Considerations

- **Embedding Generation**: ~50-100ms per claim (first time may be slower due to model loading)
- **Vector Search**: ~10-50ms for top-5 similar claims
- **PDF Extraction**: Depends on PDF complexity, typically 100-500ms
- **OCR**: Depends on image size and complexity, typically 500ms-2s

## Limitations

1. **OCR Accuracy**: Image OCR depends on image quality and text clarity
2. **PDF Format**: Complex PDFs with images may require additional processing
3. **Language Support**: Default embedding model supports English (other languages may need different models)
4. **Metadata Extraction**: Regex-based extraction may miss some variations

## Future Enhancements

- Add support for additional file formats (Word, Excel)
- Implement batch processing for multiple claims
- Add authentication and authorization
- Deploy with Docker containerization
- Add monitoring and logging
- Support for custom embedding models
- Fine-tuning similarity thresholds per claim type

## License

This project is provided as-is for demonstration purposes.

## Support

For issues or questions, please refer to the code documentation or create an issue in the repository.
