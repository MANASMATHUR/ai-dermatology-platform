from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from contextlib import asynccontextmanager
import uvicorn
from backend.app.core.config import settings

# ==========================================
# Application Lifecycle
# ==========================================

@asynccontextmanager
async def lifespan(app: FastAPI):
    print(" Starting AI Dermatology Backend...")
    
    # Initialize AI models here later
    # Example:
    # load_yolo_model()
    # load_segmentation_model()

    yield

    print(" Shutting down AI Dermatology Backend...")


# ==========================================
# FastAPI App Initialization
# ==========================================

app = FastAPI(
    title="AI Dermatology Platform",
    description="AI-powered skin analysis backend",
    version="1.0.0",
    lifespan=lifespan
)


# ==========================================
# CORS Configuration
# ==========================================

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Change later in production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ==========================================
# Root Endpoint
# ==========================================

@app.get("/")
async def root():
    return {
        "status": "success",
        "message": "AI Dermatology Backend Running",
        "version": "1.0.0"
    }


# ==========================================
# Health Check Endpoint
# ==========================================

@app.get("/health")
async def health_check():
    return {
        "status": "healthy",
        "server": "running"
    }


# ==========================================
# Future AI Routes Placeholder
# ==========================================

@app.get("/api/v1/status")
async def api_status():
    return {
        "api": "online",
        "ai_models": "not_loaded_yet"
    }


# ==========================================
# Global Exception Handler
# ==========================================

@app.exception_handler(Exception)
async def global_exception_handler(request, exc):
    return JSONResponse(
        status_code=500,
        content={
            "status": "error",
            "message": str(exc)
        }
    )


# ==========================================
# Run Locally
# ==========================================

if __name__ == "__main__":
    uvicorn.run(
        "backend.app.main:app",
        host="0.0.0.0",
        port=8000,
        reload=True
    )


# ==========================================
# config
# ==========================================

@app.get("/config-check")
async def config_check():
    return {
        "mongodb": settings.MONGODB_URL,
        "redis": settings.REDIS_URL,
        "supabase": settings.SUPABASE_URL
    }
