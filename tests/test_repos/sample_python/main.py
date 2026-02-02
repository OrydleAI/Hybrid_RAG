"""
Sample Python module for testing Tree-sitter parser.
Contains functions, classes, imports, and docstrings.
"""

from typing import Optional, List, Dict, Any
from dataclasses import dataclass
from abc import ABC, abstractmethod
import asyncio
import json


@dataclass
class User:
    """Represents a user in the system."""
    id: str
    name: str
    email: str
    is_active: bool = True


@dataclass
class AuthResult:
    """Result of an authentication attempt."""
    success: bool
    user: Optional[User] = None
    error: Optional[str] = None


class BaseService(ABC):
    """Abstract base class for services."""
    
    @abstractmethod
    async def initialize(self) -> None:
        """Initialize the service."""
        pass
    
    @abstractmethod
    async def shutdown(self) -> None:
        """Shutdown the service."""
        pass


class AuthService(BaseService):
    """
    Authentication service for user management.
    
    Handles user login, logout, and session management.
    Uses async/await for non-blocking operations.
    """
    
    API_BASE_URL = "https://api.example.com"
    
    def __init__(self, api_url: Optional[str] = None):
        """
        Initialize the auth service.
        
        Args:
            api_url: Optional API base URL override
        """
        self.api_url = api_url or self.API_BASE_URL
        self._token: Optional[str] = None
        self._user: Optional[User] = None
    
    async def initialize(self) -> None:
        """Initialize the service (connect to API)."""
        # Placeholder for initialization logic
        pass
    
    async def shutdown(self) -> None:
        """Shutdown the service (cleanup connections)."""
        self._token = None
        self._user = None
    
    async def sign_in(self, email: str, password: str) -> AuthResult:
        """
        Sign in a user with email and password.
        
        Args:
            email: User's email address
            password: User's password
            
        Returns:
            AuthResult with success status and user data
        """
        # Simulate async API call
        await asyncio.sleep(0.1)
        
        # Mock validation
        if not validate_email(email):
            return AuthResult(success=False, error="Invalid email format")
        
        if len(password) < 8:
            return AuthResult(success=False, error="Password too short")
        
        # Mock successful login
        user = User(
            id="user_123",
            name=email.split("@")[0],
            email=email
        )
        
        self._token = "mock_token_xyz"
        self._user = user
        
        return AuthResult(success=True, user=user)
    
    def sign_out(self) -> None:
        """Sign out the current user."""
        self._token = None
        self._user = None
    
    @property
    def is_authenticated(self) -> bool:
        """Check if a user is currently authenticated."""
        return self._token is not None
    
    @property
    def current_user(self) -> Optional[User]:
        """Get the currently authenticated user."""
        return self._user


def validate_email(email: str) -> bool:
    """
    Validate email format.
    
    Args:
        email: Email address to validate
        
    Returns:
        True if email format is valid
    """
    import re
    pattern = r'^[^\s@]+@[^\s@]+\.[^\s@]+$'
    return bool(re.match(pattern, email))


def create_auth_service(api_url: Optional[str] = None) -> AuthService:
    """
    Factory function to create an AuthService instance.
    
    Args:
        api_url: Optional API URL override
        
    Returns:
        New AuthService instance
    """
    return AuthService(api_url)


async def main():
    """Main entry point for testing."""
    service = create_auth_service()
    await service.initialize()
    
    result = await service.sign_in("test@example.com", "password123")
    
    if result.success:
        print(f"Logged in as: {result.user.name}")
    else:
        print(f"Login failed: {result.error}")
    
    await service.shutdown()


if __name__ == "__main__":
    asyncio.run(main())
