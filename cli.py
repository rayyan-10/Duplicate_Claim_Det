"""
CLI interface for Duplicate Claim Detection Agent.
Terminal-based interface with user management (PIN-based authentication).
"""
import sys
from app.services.user_service import UserService
from app.agent.agent import ClaimDetectionAgent
from app.services.embeddings import EmbeddingService
from app.services.duplicate_checker import DuplicateChecker
from app.db.chroma_client import ChromaDBClient
from app.db.sqlite_client import SQLiteClient


def print_separator():
    """Print a separator line."""
    print("=" * 70)


def print_header(title: str):
    """Print a formatted header."""
    print_separator()
    print(f"  {title}")
    print_separator()


def print_result(result: dict):
    """Print detection result in a formatted way."""
    status = result.get("status", "unknown").upper()
    score = result.get("similarity_score", 0.0)
    
    print(f"\n{'='*70}")
    print(f"  RESULT: {status}")
    print(f"  Similarity Score: {score:.4f}")
    print(f"{'='*70}")
    
    matched_claims = result.get("matched_claims", [])
    if matched_claims:
        print(f"\n  Matched Claims ({len(matched_claims)}):")
        for i, claim in enumerate(matched_claims[:3], 1):  # Show top 3
            print(f"\n  [{i}] Claim ID: {claim.get('claim_id', 'N/A')[:8]}...")
            print(f"      Similarity: {claim.get('similarity_score', 0):.4f}")
            rule_matches = claim.get('rule_matches', {})
            if rule_matches:
                matches = [k.replace('_match', '') for k, v in rule_matches.items() if v]
                if matches:
                    print(f"      Rule Matches: {', '.join(matches)}")
    else:
        print("\n  No similar claims found.")
    
    print(f"\n{'='*70}\n")


def main():
    """Main CLI function."""
    print_header("DUPLICATE CLAIM DETECTION AGENT")
    
    # Initialize services
    print("\nInitializing services...")
    try:
        user_service = UserService()
        sqlite_client = SQLiteClient()
        chroma_client = ChromaDBClient()
        embedding_service = EmbeddingService()
        duplicate_checker = DuplicateChecker(chroma_client, embedding_service)
        
        # Initialize LangChain agent with deterministic executor
        agent = ClaimDetectionAgent(
            embedding_service=embedding_service,
            chroma_client=chroma_client,
            duplicate_checker=duplicate_checker,
            sqlite_client=sqlite_client
        )
        print("Services and LangChain agent initialized successfully!\n")
    except Exception as e:
        print(f"Error initializing services: {e}")
        return
    
    # Main menu loop
    while True:
        print_header("MAIN MENU")
        print("1) New User")
        print("2) Existing User")
        print("3) Exit")
        
        choice = input("\nSelect an option (1-3): ").strip()
        
        if choice == "1":
            # New User Flow
            print_header("NEW USER REGISTRATION")
            name = input("Enter your name: ").strip()
            
            if not name:
                print("Error: Name cannot be empty. Please try again.\n")
                continue
            
            try:
                user = user_service.create_user(name)
                print_separator()
                print(f"  Welcome, {user['name']}!")
                print(f"  Your 4-digit PIN: {user['pin']}")
                print(f"  Please remember this PIN for future logins.")
                print_separator()
                
                # Get claim text
                print("\nEnter your claim text (press Enter twice to submit):")
                claim_lines = []
                empty_count = 0
                
                while True:
                    line = input()
                    if not line.strip():
                        empty_count += 1
                        if empty_count >= 2:
                            break
                    else:
                        empty_count = 0
                        claim_lines.append(line)
                
                claim_text = "\n".join(claim_lines).strip()
                
                if not claim_text:
                    print("Error: Claim text cannot be empty.\n")
                    continue
                
                # Process claim through LangChain agent
                print("\nProcessing claim through LangChain agent...")
                result = agent.process_claim(
                    input_type="text",
                    content=claim_text,
                    user_id=user["user_id"],
                    user_name=user["name"],
                    store=True
                )
                
                if "error" in result:
                    print(f"Error: {result['error']}\n")
                    continue
                
                print_result(result)
                print(f"Claim ID: {result.get('claim_id', 'N/A')}\n")
                
            except Exception as e:
                print(f"Error: {e}\n")
                continue
        
        elif choice == "2":
            # Existing User Flow
            print_header("EXISTING USER LOGIN")
            pin = input("Enter your 4-digit PIN: ").strip()
            
            user = user_service.get_user_by_pin(pin)
            if not user:
                print("Error: Invalid PIN. Please try again.\n")
                continue
            
            print_separator()
            print(f"  Welcome back, {user['name']}!")
            print_separator()
            
            # Get claim text
            print("\nEnter your claim text (press Enter twice to submit):")
            claim_lines = []
            empty_count = 0
            
            while True:
                line = input()
                if not line.strip():
                    empty_count += 1
                    if empty_count >= 2:
                        break
                else:
                    empty_count = 0
                    claim_lines.append(line)
            
            claim_text = "\n".join(claim_lines).strip()
            
            if not claim_text:
                print("Error: Claim text cannot be empty.\n")
                continue
            
            # Process claim through LangChain agent
            print("\nProcessing claim through LangChain agent...")
            result = agent.process_claim(
                input_type="text",
                content=claim_text,
                user_id=user["user_id"],
                user_name=user["name"],
                store=True
            )
            
            if "error" in result:
                print(f"Error: {result['error']}\n")
                continue
            
            print_result(result)
            print(f"Claim ID: {result.get('claim_id', 'N/A')}\n")
        
        elif choice == "3":
            print("\nThank you for using Duplicate Claim Detection Agent. Goodbye!\n")
            break
        
        else:
            print("Invalid choice. Please select 1, 2, or 3.\n")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n\nProgram interrupted. Goodbye!")
        sys.exit(0)
    except Exception as e:
        print(f"\nUnexpected error: {e}")
        sys.exit(1)
