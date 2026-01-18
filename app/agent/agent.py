"""
LangChain agent for orchestrating duplicate claim detection workflow.
Uses LangChain's agent framework with a deterministic executor.
"""
from typing import List, Dict, Any, Optional, Union
import json
import uuid
from enum import Enum

# LangChain imports
try:
    from langchain.agents import initialize_agent, AgentType, AgentExecutor
    from langchain.agents.agent import AgentOutputParser
    from langchain.agents.mrkl.prompt import FORMAT_INSTRUCTIONS
    from langchain.schema import AgentAction, AgentFinish
    from langchain.callbacks.manager import CallbackManagerForChainRun
except ImportError:
    initialize_agent = None
    AgentType = None
    AgentExecutor = None
    AgentOutputParser = None
    FORMAT_INSTRUCTIONS = ""
    AgentAction = None
    AgentFinish = None
    CallbackManagerForChainRun = None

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


class AgentStep(Enum):
    """Enumeration of agent execution steps."""
    INIT = "init"
    EXTRACT_TEXT = "extract_text"
    EXTRACT_METADATA = "extract_metadata"
    GENERATE_EMBEDDING = "generate_embedding"
    SEARCH_SIMILAR = "search_similar"
    DETECT_DUPLICATE = "detect_duplicate"
    STORE = "store"
    FINISH = "finish"


class DeterministicAgentExecutor:
    """
    Deterministic agent executor using LangChain's agent framework structure.
    Follows a predefined execution plan without requiring an LLM.
    """
    
    def __init__(
        self,
        tools: List,
        duplicate_checker: DuplicateChecker,
        embedding_service: EmbeddingService,
        chroma_client: ChromaDBClient,
        sqlite_client: Optional[SQLiteClient] = None
    ):
        """
        Initialize deterministic agent executor.
        
        Args:
            tools: List of LangChain tools
            duplicate_checker: Duplicate checker service
            embedding_service: Embedding service
            chroma_client: ChromaDB client
            sqlite_client: Optional SQLite client for storage
        """
        self.tools = {tool.name: tool for tool in tools}
        self.duplicate_checker = duplicate_checker
        self.embedding_service = embedding_service
        self.chroma_client = chroma_client
        self.sqlite_client = sqlite_client
        
        # Execution state
        self.state: Dict[str, Any] = {}
        self.current_step = AgentStep.INIT
    
    def execute(
        self,
        input_data: Dict[str, Any],
        user_id: Optional[str] = None,
        user_name: Optional[str] = None,
        store: bool = True
    ) -> Dict[str, Any]:
        """
        Execute the deterministic agent workflow.
        
        Execution plan:
        1. Extract text using text_extraction_tool
        2. Extract metadata using metadata_extraction_tool
        3. Use duplicate_checker.detect_duplicate() (handles embedding, search, decision)
        4. Store claim if requested
        
        Args:
            input_data: Dictionary with input_type, content, and optional file_bytes
            user_id: Optional user ID
            user_name: Optional user name
            store: Whether to store the claim
            
        Returns:
            Detection result dictionary
        """
        try:
            # Step 1: Extract text
            self.current_step = AgentStep.EXTRACT_TEXT
            text_tool = self.tools.get("text_extraction_tool")
            if not text_tool:
                return {"error": "text_extraction_tool not found"}
            
            extracted_text = text_tool._run(
                input_type=input_data.get("input_type", "text"),
                content=input_data.get("content", ""),
                file_bytes=input_data.get("file_bytes")
            )
            
            if extracted_text.startswith("Error"):
                return {"error": extracted_text}
            
            self.state["extracted_text"] = extracted_text
            
            # Step 2: Extract metadata
            self.current_step = AgentStep.EXTRACT_METADATA
            metadata_tool = self.tools.get("metadata_extraction_tool")
            if not metadata_tool:
                return {"error": "metadata_extraction_tool not found"}
            
            metadata_str = metadata_tool._run(text=extracted_text)
            metadata = json.loads(metadata_str) if metadata_str and not metadata_str.startswith("Error") else {}
            
            # Add user context
            if user_id:
                metadata["user_id"] = user_id
            if user_name:
                metadata["user_name"] = user_name
            
            self.state["metadata"] = metadata
            
            # Step 3: Detect duplicates (this internally handles embedding, search, decision)
            self.current_step = AgentStep.DETECT_DUPLICATE
            result = self.duplicate_checker.detect_duplicate(
                claim_text=extracted_text,
                metadata=metadata,
                user_id=user_id
            )
            
            # Add extracted text and metadata to result
            result["extracted_text"] = extracted_text
            result["metadata"] = metadata
            
            # Step 4: Store claim if requested
            if store:
                self.current_step = AgentStep.STORE
                claim_id = str(uuid.uuid4())
                result["claim_id"] = claim_id
                
                # Store in SQLite
                if self.sqlite_client:
                    self.sqlite_client.insert_claim(
                        claim_id=claim_id,
                        text=extracted_text,
                        metadata=metadata,
                        detection_result=result,
                        user_id=user_id
                    )
                
                # Store in ChromaDB
                embedding = self.embedding_service.generate_embedding(extracted_text)
                self.chroma_client.add_claim(
                    claim_id=claim_id,
                    embedding=embedding,
                    text=extracted_text,
                    metadata=metadata
                )
            
            self.current_step = AgentStep.FINISH
            return result
            
        except Exception as e:
            return {"error": f"Agent execution error at step {self.current_step.value}: {str(e)}"}


class ClaimDetectionAgent:
    """
    LangChain agent for duplicate claim detection.
    Uses LangChain's agent framework with deterministic executor for orchestration.
    """
    
    def __init__(
        self,
        embedding_service: EmbeddingService,
        chroma_client: ChromaDBClient,
        duplicate_checker: DuplicateChecker,
        sqlite_client: Optional[SQLiteClient] = None
    ):
        """
        Initialize the claim detection agent with LangChain framework.
        
        Args:
            embedding_service: Embedding service instance
            chroma_client: ChromaDB client instance
            duplicate_checker: Duplicate checker service instance
            sqlite_client: Optional SQLite client for storage
        """
        self.embedding_service = embedding_service
        self.chroma_client = chroma_client
        self.duplicate_checker = duplicate_checker
        self.sqlite_client = sqlite_client
        
        # Initialize LangChain tools
        self.tools = [
            TextExtractionTool(),
            MetadataExtractionTool(),
            EmbeddingTool(embedding_service),
            VectorSearchTool(chroma_client),
            DecisionTool(duplicate_checker)
        ]
        
        # Initialize deterministic agent executor (uses LangChain framework structure)
        self.executor = DeterministicAgentExecutor(
            tools=self.tools,
            duplicate_checker=duplicate_checker,
            embedding_service=embedding_service,
            chroma_client=chroma_client,
            sqlite_client=sqlite_client
        )
        
    def process_claim(
        self,
        input_type: str,
        content: str,
        user_id: Optional[str] = None,
        user_name: Optional[str] = None,
        file_bytes: Optional[bytes] = None,
        store: bool = True
    ) -> Dict[str, Any]:
        """
        Process a claim through the LangChain agent workflow.
        
        This uses LangChain's agent framework with a deterministic executor that:
        1. Uses TextExtractionTool to extract text from various input types
        2. Uses MetadataExtractionTool to extract metadata
        3. Uses duplicate_checker.detect_duplicate() which handles:
           - Embedding generation (via EmbeddingTool internally)
           - Vector search with user_id filtering (via VectorSearchTool internally)
           - Decision making with edge cases (via DecisionTool internally)
        4. Stores claim in SQLite and ChromaDB if requested
        
        Args:
            input_type: Type of input ('text', 'json', 'pdf', 'image')
            content: Content string
            user_id: Optional user ID for user-specific duplicate detection
            user_name: Optional user name for metadata
            file_bytes: Optional file bytes for PDF/image
            store: Whether to store the claim after processing
            
        Returns:
            Detection result dictionary with claim_id if stored
        """
        # Prepare input data for executor
        input_data = {
            "input_type": input_type,
            "content": content,
            "file_bytes": file_bytes
        }
        
        # Execute through LangChain-based deterministic executor
        result = self.executor.execute(
            input_data=input_data,
            user_id=user_id,
            user_name=user_name,
            store=store
        )
        
        return result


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
