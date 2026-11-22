import os
from typing import Optional
from pydantic_settings import BaseSettings, SettingsConfigDict

class Settings(BaseSettings):
    GOOGLE_API_KEY: Optional[str] = None
    XAI_API_KEY: Optional[str] = None
    REDIS_URL: str = "redis://localhost:6379/0"
    DATABASE_URL: str = "postgresql+asyncpg://postgres:12345678@localhost:5432/app"
    SYNC_DATABASE_URL: str = "sqlite:///./test.db"
    NOTION_API: Optional[str] = None
    GOOGLE_DRIVE_CREDENTIALS: Optional[str] = None
    MCP_URL: str = "http://localhost:8000/mcp"
    GEMINI_API_KEY: Optional[str] = None
    
    
    JWT_SECRET_KEY: str = "supersecret-jwt-key-for-development-change-in-production"
    JWT_ALGORITHM: str = "HS256"
    
    # Notion OAuth
    NOTION_OAUTH_CLIENT_ID: Optional[str] = None
    NOTION_OAUTH_CLIENT_SECRET: Optional[str] = None
    NOTION_OAUTH_REDIRECT_URI: str = "http://localhost:8000/auth/notion/callback"
    NOTION_TOKEN_ENCRYPTION_KEY: str = "LNLrd-Zzp9hhIcrOaFuYUwF4QN5tE-o1NThDVYaVWSM="

    # MCP Multi-tenant Architecture (Phase 3 & 4)
    MCP_GATEWAY_SECRET: str = "supersecret-mcp-gateway-secret"
    NOTION_MCP_URL: str = "http://localhost:8001/mcp"
    
    # thres_hold select tool congig
    SIMILARITY_THRESHOLD: float = 0.15


    
    ACCESS_TOKEN_EXPIRE_MINUTES: int = 60 * 24 * 7  # 7 days
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore"
    )

settings = Settings()
