"""
LangChain agent for orchestrating duplicate claim detection workflow.
"""
from typing import List, Dict, Any, Optional
import json

# Optional imports for LangChain agent executor (not required for direct workflow)
try:
    from langchain.agents import initialize_agent, AgentType, AgentExecutor
except ImportError:
    initialize_agent = None
    AgentType = None
    AgentExecutor = None

try:
    from langchain.llms import OpenAI
except ImportError:
    OpenAI = None

try:
    from langchain_openai import ChatOpenAI
except ImportError:
    ChatOpenAI = None

from app.agent.tools import (
    TextExtractionTool,
    MetadataExtractionTool,
    EmbeddingTool,
    VectorSearchTool,
    DecisionTool
)
from app.services.embeddings import EmbeddingService
from app.services.duplicate_checker import DuplicateChecker
from app.db.chroma_client import ChromaDBClient
from app.db.sqlite_client import SQLiteClient


class ClaimDetectionAgent:
    """LangChain agent for duplicate claim detection."""
    
    def __init__(
        self,
        embedding_service: EmbeddingService,
        chroma_client: ChromaDBClient,
        duplicate_checker: DuplicateChecker
    ):
        """
        Initialize the claim detection agent.
        
        Args:
            embedding_service: Embedding service instance
            chroma_client: ChromaDB client instance
            duplicate_checker: Duplicate checker service instance
        """
        self.embedding_service = embedding_service
        self.chroma_client = chroma_client
        self.duplicate_checker = duplicate_checker
        
        # Initialize tools
        self.tools = [
            TextExtractionTool(),
            MetadataExtractionTool(),
            EmbeddingTool(embedding_service),
            VectorSearchTool(chroma_client),
            DecisionTool(duplicate_checker)
        ]
        
        # Since we're not using paid APIs, we'll use a simple LLM-free approach
        # For LangChain agent, we can use a mock LLM or use the agent without LLM
        # In this case, we'll implement a custom executor that uses the tools directly
        
    def process_claim(
        self,
        input_type: str,
        content: str,
        file_bytes: Optional[bytes] = None
    ) -> Dict[str, Any]:
        """
        Process a claim through the agent workflow.
        
        This orchestrates the tools in sequence:
        1. Extract text
        2. Extract metadata
        3. Generate embedding
        4. Search for similar claims
        5. Make duplicate detection decision
        
        Args:
            input_type: Type of input ('text', 'json', 'pdf', 'image')
            content: Content string
            file_bytes: Optional file bytes for PDF/image
            
        Returns:
            Detection result dictionary
        """
        try:
            # Step 1: Extract text
            text_extractor = TextExtractionTool()
            extracted_text = text_extractor._run(
                input_type=input_type,
                content=content,
                file_bytes=file_bytes
            )
            
            if extracted_text.startswith("Error"):
                return {"error": extracted_text}
            
            # Step 2: Extract metadata
            metadata_extractor = MetadataExtractionTool()
            metadata_str = metadata_extractor._run(text=extracted_text)
            metadata = json.loads(metadata_str) if metadata_str and not metadata_str.startswith("Error") else {}
            
            # Step 3: Generate embedding
            embedding_tool = EmbeddingTool(self.embedding_service)
            embedding_str = embedding_tool._run(text=extracted_text)
            embedding = json.loads(embedding_str) if embedding_str and not embedding_str.startswith("Error") else None
            
            if embedding is None:
                return {"error": "Failed to generate embedding"}
            
            # Step 4: Search for similar claims
            vector_search_tool = VectorSearchTool(self.chroma_client)
            similar_claims_str = vector_search_tool._run(embedding=embedding, top_k=5)
            similar_claims = json.loads(similar_claims_str) if similar_claims_str and not similar_claims_str.startswith("Error") else []
            
            # Step 5: Make decision
            decision_tool = DecisionTool(self.duplicate_checker)
            similarity_scores = [c.get("similarity_score", 0) for c in similar_claims]
            decision_str = decision_tool._run(
                similarity_scores=similarity_scores,
                metadata=metadata,
                matched_claims=similar_claims
            )
            
            result = json.loads(decision_str) if decision_str and not decision_str.startswith("Error") else {}
            
            # Add extracted text and metadata to result
            result["extracted_text"] = extracted_text
            result["metadata"] = metadata
            
            return result
            
        except Exception as e:
            return {"error": f"Agent processing error: {str(e)}"}


class LangChainAgentExecutor:
    """
    Alternative agent executor using LangChain's agent framework.
    Note: This requires an LLM. For a free solution, we use the direct workflow above.
    """
    
    def __init__(
        self,
        embedding_service: EmbeddingService,
        chroma_client: ChromaDBClient,
        duplicate_checker: DuplicateChecker,
        llm=None
    ):
        """
        Initialize LangChain agent executor.
        
        Args:
            embedding_service: Embedding service instance
            chroma_client: ChromaDB client instance
            duplicate_checker: Duplicate checker service instance
            llm: Optional LLM instance (if None, agent will use direct tool calls)
        """
        self.embedding_service = embedding_service
        self.chroma_client = chroma_client
        self.duplicate_checker = duplicate_checker
        
        # Initialize tools
        self.tools = [
            TextExtractionTool(),
            MetadataExtractionTool(),
            EmbeddingTool(embedding_service),
            VectorSearchTool(chroma_client),
            DecisionTool(duplicate_checker)
        ]
        
        self.llm = llm
        
        # If LLM is provided, initialize LangChain agent
        if self.llm is not None and initialize_agent is not None and AgentType is not None:
            try:
                self.agent = initialize_agent(
                    tools=self.tools,
                    llm=self.llm,
                    agent=AgentType.ZERO_SHOT_REACT_DESCRIPTION,
                    verbose=True
                )
            except Exception as e:
                print(f"Warning: Could not initialize LangChain agent: {e}")
                self.agent = None
        else:
            self.agent = None
