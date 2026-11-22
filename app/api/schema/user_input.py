from pydantic import BaseModel, Field
from typing import List, Optional
class UserInput(BaseModel):
    user_id: str
    conversation_id: Optional[str] = Field(default=None, description="ID của cuộc trò chuyện")
    user_input: str
    api_key: Optional[str] = Field(default="default-key", description="API key for authentication")
    scope: List[str] = Field(default_factory=list, description="Scope of the request")
  
