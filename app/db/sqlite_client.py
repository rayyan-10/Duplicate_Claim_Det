"""
SQLite database client for storing claims and detection results.
"""
import sqlite3
from datetime import datetime
from typing import Optional, Dict, Any
import json
import os


class SQLiteClient:
    """SQLite client for claim storage."""
    
    def __init__(self, db_path: str = "claims.db"):
        """
        Initialize SQLite client.
        
        Args:
            db_path: Path to SQLite database file
        """
        self.db_path = db_path
        self._init_db()
    
    def _init_db(self):
        """Initialize database and create tables if they don't exist."""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS claims (
                id TEXT PRIMARY KEY,
                text TEXT NOT NULL,
                metadata_json TEXT,
                detection_result TEXT,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        """)
        
        # Migration: Add user_id column if it doesn't exist
        try:
            cursor.execute("ALTER TABLE claims ADD COLUMN user_id TEXT")
        except sqlite3.OperationalError:
            pass  # Column already exists
        
        conn.commit()
        conn.close()
    
    def insert_claim(
        self,
        claim_id: str,
        text: str,
        metadata: Optional[Dict[str, Any]] = None,
        detection_result: Optional[Dict[str, Any]] = None,
        user_id: Optional[str] = None
    ):
        """
        Insert a new claim into the database.
        
        Args:
            claim_id: Unique claim identifier
            text: Claim text
            metadata: Optional metadata dictionary
            detection_result: Optional detection result dictionary
        """
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        metadata_json = json.dumps(metadata) if metadata else None
        result_json = json.dumps(detection_result) if detection_result else None
        
        # Check if user_id column exists
        cursor.execute("PRAGMA table_info(claims)")
        columns = [col[1] for col in cursor.fetchall()]
        
        if "user_id" in columns:
            cursor.execute("""
                INSERT INTO claims (id, text, metadata_json, detection_result, user_id)
                VALUES (?, ?, ?, ?, ?)
            """, (claim_id, text, metadata_json, result_json, user_id))
        else:
            cursor.execute("""
                INSERT INTO claims (id, text, metadata_json, detection_result)
                VALUES (?, ?, ?, ?)
            """, (claim_id, text, metadata_json, result_json))
        
        conn.commit()
        conn.close()
    
    def get_claim(self, claim_id: str) -> Optional[Dict[str, Any]]:
        """
        Retrieve a claim by ID.
        
        Args:
            claim_id: Claim identifier
            
        Returns:
            Claim dictionary or None if not found
        """
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        cursor = conn.cursor()
        
        cursor.execute("SELECT * FROM claims WHERE id = ?", (claim_id,))
        row = cursor.fetchone()
        
        conn.close()
        
        if row:
            return {
                "id": row["id"],
                "text": row["text"],
                "metadata_json": json.loads(row["metadata_json"]) if row["metadata_json"] else {},
                "detection_result": json.loads(row["detection_result"]) if row["detection_result"] else {},
                "created_at": datetime.fromisoformat(row["created_at"]) if row["created_at"] else None
            }
        return None
    
    def update_detection_result(self, claim_id: str, detection_result: Dict[str, Any]):
        """
        Update detection result for a claim.
        
        Args:
            claim_id: Claim identifier
            detection_result: Detection result dictionary
        """
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        result_json = json.dumps(detection_result)
        
        cursor.execute("""
            UPDATE claims
            SET detection_result = ?
            WHERE id = ?
        """, (result_json, claim_id))
        
        conn.commit()
        conn.close()
    
    def get_all_claims(self) -> list:
        """
        Retrieve all claims from database.
        
        Returns:
            List of claim dictionaries
        """
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        cursor = conn.cursor()
        
        cursor.execute("SELECT * FROM claims ORDER BY created_at DESC")
        rows = cursor.fetchall()
        
        conn.close()
        
        return [
            {
                "id": row["id"],
                "text": row["text"],
                "metadata_json": json.loads(row["metadata_json"]) if row["metadata_json"] else {},
                "detection_result": json.loads(row["detection_result"]) if row["detection_result"] else {},
                "created_at": datetime.fromisoformat(row["created_at"]) if row["created_at"] else None
            }
            for row in rows
        ]
