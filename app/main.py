from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api.auth_router import router as auth_router
from app.api.job_router import router as job_router
from app.api.question_router import router as question_router
from app.api.notion_oauth_router import router as notion_oauth_router
from app.api.conversation_router import router as conversation_router

app = FastAPI(
    title="Assistant App & Agentic Orchestration Framework",
    description="Microservice API for Orchestration Agent, Question Agent, and Celery Worker Pipelines.",
    version="1.4.0",
)

# CORS configuration
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Register API routers
app.include_router(auth_router)
app.include_router(notion_oauth_router)
app.include_router(job_router)
app.include_router(question_router)
app.include_router(conversation_router)


@app.get("/health", tags=["Health"])
async def health_check():
    return {
        "status": "healthy",
        "service": "assistant-app",
        "version": "1.3.0",
    }
