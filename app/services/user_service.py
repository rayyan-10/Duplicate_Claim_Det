"""
User management service for handling user registration and authentication.
"""
import sqlite3
import random
from typing import Optional, Dict, Any
from datetime import datetime


class UserService:
    """Service for managing users and 4-digit PINs."""
    
    def __init__(self, db_path: str = "claims.db"):
        """
        Initialize user service.
        
        Args:
            db_path: Path to SQLite database file
        """
        self.db_path = db_path
        self._init_users_table()
    
    def _init_users_table(self):
        """Initialize users table if it doesn't exist."""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS users (
                user_id TEXT PRIMARY KEY,
                name TEXT NOT NULL,
                pin TEXT NOT NULL UNIQUE,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        """)
        
        conn.commit()
        conn.close()
    
    def generate_pin(self) -> str:
        """
        Generate a unique 4-digit PIN.
        
        Returns:
            4-digit PIN string
        """
        while True:
            pin = f"{random.randint(1000, 9999)}"
            # Check if PIN already exists
            if not self.get_user_by_pin(pin):
                return pin
    
    def create_user(self, name: str) -> Dict[str, str]:
        """
        Create a new user with a generated 4-digit PIN.
        
        Args:
            name: User's name
            
        Returns:
            Dictionary with user_id, name, and pin
        """
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        # Generate unique PIN
        pin = self.generate_pin()
        
        # Generate user ID
        import uuid
        user_id = str(uuid.uuid4())
        
        try:
            cursor.execute("""
                INSERT INTO users (user_id, name, pin)
                VALUES (?, ?, ?)
            """, (user_id, name.strip(), pin))
            
            conn.commit()
            conn.close()
            
            return {
                "user_id": user_id,
                "name": name.strip(),
                "pin": pin
            }
        except sqlite3.IntegrityError:
            conn.close()
            # If PIN collision (unlikely), try again
            return self.create_user(name)
    
    def get_user_by_pin(self, pin: str) -> Optional[Dict[str, Any]]:
        """
        Get user by PIN.
        
        Args:
            pin: 4-digit PIN
            
        Returns:
            User dictionary or None if not found
        """
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        cursor = conn.cursor()
        
        cursor.execute("SELECT * FROM users WHERE pin = ?", (pin.strip(),))
        row = cursor.fetchone()
        
        conn.close()
        
        if row:
            return {
                "user_id": row["user_id"],
                "name": row["name"],
                "pin": row["pin"],
                "created_at": row["created_at"]
            }
        return None
    
    def get_user_by_id(self, user_id: str) -> Optional[Dict[str, Any]]:
        """
        Get user by user_id.
        
        Args:
            user_id: User ID
            
        Returns:
            User dictionary or None if not found
        """
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        cursor = conn.cursor()
        
        cursor.execute("SELECT * FROM users WHERE user_id = ?", (user_id,))
        row = cursor.fetchone()
        
        conn.close()
        
        if row:
            return {
                "user_id": row["user_id"],
                "name": row["name"],
                "pin": row["pin"],
                "created_at": row["created_at"]
            }
        return None
