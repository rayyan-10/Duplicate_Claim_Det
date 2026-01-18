"""
Streamlit UI for Duplicate Claim Detection Agent.
Professional web interface with user management and file upload support.
"""
import streamlit as st
import uuid
import json
from typing import Optional
import io

from app.services.user_service import UserService
from app.agent.agent import ClaimDetectionAgent
from app.services.embeddings import EmbeddingService
from app.services.duplicate_checker import DuplicateChecker
from app.db.chroma_client import ChromaDBClient
from app.db.sqlite_client import SQLiteClient


# Page configuration
st.set_page_config(
    page_title="Duplicate Claim Detection Agent",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for better styling
st.markdown("""
    <style>
    .main-header {
        font-size: 2.5rem;
        font-weight: bold;
        text-align: center;
        color: #1f77b4;
        padding: 1rem 0;
        border-bottom: 3px solid #1f77b4;
        margin-bottom: 2rem;
    }
    .result-box {
        padding: 1.5rem;
        border-radius: 10px;
        margin: 1rem 0;
    }
    .status-duplicate {
        background-color: #ffebee;
        border-left: 5px solid #f44336;
    }
    .status-near-duplicate {
        background-color: #fff3e0;
        border-left: 5px solid #ff9800;
    }
    .status-unique {
        background-color: #e8f5e9;
        border-left: 5px solid #4caf50;
    }
    .info-box {
        background-color: #e3f2fd;
        padding: 1rem;
        border-radius: 5px;
        margin: 0.5rem 0;
    }
    .metric-card {
        background-color: #f5f5f5;
        padding: 1rem;
        border-radius: 5px;
        text-align: center;
    }
    </style>
""", unsafe_allow_html=True)


@st.cache_resource
def initialize_services():
    """Initialize all services (cached for performance)."""
    try:
        user_service = UserService()
        sqlite_client = SQLiteClient()
        chroma_client = ChromaDBClient()
        embedding_service = EmbeddingService()
        duplicate_checker = DuplicateChecker(chroma_client, embedding_service)
        
        agent = ClaimDetectionAgent(
            embedding_service=embedding_service,
            chroma_client=chroma_client,
            duplicate_checker=duplicate_checker,
            sqlite_client=sqlite_client
        )
        
        return user_service, agent, None
    except Exception as e:
        return None, None, str(e)


def display_result(result: dict):
    """Display detection result in a structured, professional way."""
    if "error" in result:
        st.error(f"❌ Error: {result['error']}")
        return
    
    status = result.get("status", "unknown").lower()
    score = result.get("similarity_score", 0.0)
    matched_claims = result.get("matched_claims", [])
    claim_id = result.get("claim_id", "N/A")
    
    # Status color mapping
    status_colors = {
        "duplicate": "#f44336",
        "near_duplicate": "#ff9800",
        "unique": "#4caf50"
    }
    status_labels = {
        "duplicate": "🔴 DUPLICATE",
        "near_duplicate": "🟠 NEAR DUPLICATE",
        "unique": "🟢 UNIQUE"
    }
    
    color = status_colors.get(status, "#757575")
    label = status_labels.get(status, status.upper())
    
    # Main result display
    st.markdown(f"""
        <div class="result-box status-{status}">
            <h2 style="color: {color}; margin-bottom: 1rem;">{label}</h2>
            <div style="display: flex; gap: 2rem; margin-top: 1rem;">
                <div>
                    <strong>Similarity Score:</strong> <span style="font-size: 1.2rem; color: {color};">{score:.4f}</span>
                </div>
                <div>
                    <strong>Claim ID:</strong> <code>{claim_id}</code>
                </div>
            </div>
        </div>
    """, unsafe_allow_html=True)
    
    # Metrics
    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric("Status", status.upper())
    with col2:
        st.metric("Similarity Score", f"{score:.4f}")
    with col3:
        st.metric("Matched Claims", len(matched_claims))
    
    # Matched claims details
    if matched_claims:
        st.subheader("📋 Matched Claims Details")
        
        for idx, claim in enumerate(matched_claims[:5], 1):  # Show top 5
            with st.expander(f"Claim {idx}: {claim.get('claim_id', 'N/A')[:12]}... (Similarity: {claim.get('similarity_score', 0):.4f})"):
                col1, col2 = st.columns(2)
                
                with col1:
                    st.write("**Claim ID:**")
                    st.code(claim.get('claim_id', 'N/A'))
                    
                    st.write("**Similarity Score:**")
                    st.progress(claim.get('similarity_score', 0))
                    st.write(f"{claim.get('similarity_score', 0):.4f}")
                
                with col2:
                    rule_matches = claim.get('rule_matches', {})
                    if rule_matches:
                        st.write("**Rule Matches:**")
                        matches_found = []
                        for rule, matched in rule_matches.items():
                            if matched:
                                rule_name = rule.replace('_match', '').replace('_', ' ').title()
                                matches_found.append(f"✓ {rule_name}")
                        
                        if matches_found:
                            for match in matches_found:
                                st.success(match)
                        else:
                            st.info("No rule matches")
                
                # Show metadata if available
                metadata = claim.get('metadata', {})
                if metadata:
                    with st.expander("View Metadata"):
                        st.json(metadata)
    else:
        st.info("✅ No similar claims found. This appears to be a unique claim.")
    
    # Extracted metadata
    metadata = result.get("metadata", {})
    if metadata:
        st.subheader("📊 Extracted Metadata")
        metadata_cols = st.columns(3)
        
        fields_to_show = {
            "date": "📅 Date",
            "amount": "💰 Amount",
            "claim_type": "🏷️ Claim Type",
            "name": "👤 Name",
            "claim_number": "🔢 Claim Number",
            "user_name": "👤 User"
        }
        
        col_idx = 0
        for key, label in fields_to_show.items():
            if key in metadata and metadata[key]:
                with metadata_cols[col_idx % 3]:
                    st.markdown(f"""
                        <div class="info-box">
                            <strong>{label}</strong><br>
                            {metadata[key]}
                        </div>
                    """, unsafe_allow_html=True)
                col_idx += 1


def main():
    """Main Streamlit application."""
    
    # Header
    st.markdown('<div class="main-header">🔍 Duplicate Claim Detection Agent</div>', unsafe_allow_html=True)
    
    # Initialize services
    if 'initialized' not in st.session_state:
        with st.spinner("Initializing services..."):
            user_service, agent, error = initialize_services()
            if error:
                st.error(f"Failed to initialize services: {error}")
                st.stop()
            st.session_state.user_service = user_service
            st.session_state.agent = agent
            st.session_state.initialized = True
    
    user_service = st.session_state.user_service
    agent = st.session_state.agent
    
    # Sidebar - User Authentication
    with st.sidebar:
        st.header("🔐 User Authentication")
        
        auth_option = st.radio(
            "Select option:",
            ["New User", "Existing User"],
            key="auth_option"
        )
        
        if auth_option == "New User":
            st.subheader("Register New User")
            new_name = st.text_input("Enter your name:", key="new_user_name")
            
            if st.button("Register", type="primary"):
                if new_name:
                    try:
                        user = user_service.create_user(new_name)
                        st.session_state.user = user
                        st.session_state.authenticated = True
                        st.success(f"✅ Registered! Your PIN: **{user['pin']}**\n\nPlease save this PIN for future logins.")
                        st.balloons()
                    except Exception as e:
                        st.error(f"Registration failed: {str(e)}")
                else:
                    st.warning("Please enter your name")
        
        else:  # Existing User
            st.subheader("Login")
            pin = st.text_input("Enter your 4-digit PIN:", type="password", key="user_pin", max_chars=4)
            
            if st.button("Login", type="primary"):
                if pin and len(pin) == 4:
                    user = user_service.get_user_by_pin(pin)
                    if user:
                        st.session_state.user = user
                        st.session_state.authenticated = True
                        st.success(f"✅ Welcome back, **{user['name']}**!")
                    else:
                        st.error("❌ Invalid PIN. Please try again.")
                else:
                    st.warning("Please enter a valid 4-digit PIN")
        
        # Show current user info
        if st.session_state.get("authenticated") and st.session_state.get("user"):
            st.divider()
            st.success(f"✅ Logged in as: **{st.session_state.user['name']}**")
            if st.button("Logout"):
                st.session_state.authenticated = False
                st.session_state.user = None
                st.rerun()
    
    # Main content area
    if not st.session_state.get("authenticated"):
        st.info("👈 Please authenticate using the sidebar to continue.")
        
        # Show instructions
        with st.expander("📖 How to Use"):
            st.markdown("""
            ### Getting Started
            1. **New User**: Enter your name in the sidebar and click "Register"
            2. **Existing User**: Enter your 4-digit PIN to login
            
            ### After Authentication
            - Upload a claim file (PDF, image) or enter text directly
            - The system will automatically:
              - Extract text and metadata
              - Check for duplicates using semantic similarity
              - Apply rule-based checks (amount, date, claim type, claim number)
              - Display results with detailed information
            
            ### Result Types
            - **🟢 UNIQUE**: No similar claims found
            - **🟠 NEAR DUPLICATE**: Similar claims found but with differences
            - **🔴 DUPLICATE**: Very similar or identical claim found
            """)
        st.stop()
    
    user = st.session_state.get("user")
    if not user:
        st.error("Authentication error. Please try again.")
        st.stop()
    
    # Main content - Claim submission
    st.header("📝 Submit Claim for Duplicate Detection")
    
    # Input method selection
    input_method = st.radio(
        "Select input method:",
        ["Text Input", "File Upload"],
        horizontal=True,
        key="input_method"
    )
    
    claim_text = None
    input_type = "text"
    file_bytes = None
    
    if input_method == "Text Input":
        st.subheader("Enter Claim Text")
        claim_text = st.text_area(
            "Claim Text:",
            height=200,
            placeholder="Enter your claim text here...\n\nExample:\nMedical claim for John Smith dated January 15, 2024. Hospital visit for flu symptoms. Total amount: $1,250.00. Claim type: Medical Emergency.",
            key="claim_text_input"
        )
        
    else:  # File Upload
        st.subheader("Upload Claim File")
        uploaded_file = st.file_uploader(
            "Choose a file",
            type=["txt", "pdf", "png", "jpg", "jpeg", "json"],
            help="Supported formats: Text (.txt), PDF (.pdf), Image (.png, .jpg, .jpeg), JSON (.json)"
        )
        
        if uploaded_file:
            file_ext = uploaded_file.name.split('.')[-1].lower()
            
            if file_ext == "json":
                input_type = "json"
                file_bytes = uploaded_file.read()
                try:
                    json_data = json.loads(file_bytes.decode('utf-8'))
                    st.json(json_data)
                    claim_text = json.dumps(json_data)
                except:
                    st.error("Invalid JSON file")
                    claim_text = None
            
            elif file_ext == "pdf":
                input_type = "pdf"
                file_bytes = uploaded_file.read()
                st.info(f"📄 PDF file uploaded: {uploaded_file.name} ({len(file_bytes)} bytes)")
            
            elif file_ext in ["png", "jpg", "jpeg"]:
                input_type = "image"
                file_bytes = uploaded_file.read()
                st.image(uploaded_file, caption=f"Image: {uploaded_file.name}")
            
            elif file_ext == "txt":
                input_type = "text"
                claim_text = uploaded_file.read().decode('utf-8')
                st.text_area("File Content:", claim_text, height=200, disabled=True)
            
            else:
                st.error(f"Unsupported file type: {file_ext}")
                claim_text = None
    
    # Submit button
    if st.button("🔍 Detect Duplicates", type="primary", use_container_width=True):
        if not claim_text and not file_bytes:
            st.warning("⚠️ Please provide claim text or upload a file")
        else:
            with st.spinner("🔄 Processing claim through LangChain agent..."):
                try:
                    # Process through agent
                    result = agent.process_claim(
                        input_type=input_type,
                        content=claim_text or "",
                        user_id=user["user_id"],
                        user_name=user["name"],
                        file_bytes=file_bytes,
                        store=True
                    )
                    
                    # Display result
                    st.divider()
                    st.header("📊 Detection Result")
                    display_result(result)
                    
                except Exception as e:
                    st.error(f"❌ Error processing claim: {str(e)}")
                    st.exception(e)
    
    # Footer
    st.divider()
    st.markdown("""
    <div style="text-align: center; color: #666; padding: 1rem;">
        <p>Duplicate Claim Detection Agent | Powered by LangChain & Streamlit</p>
    </div>
    """, unsafe_allow_html=True)


if __name__ == "__main__":
    main()
