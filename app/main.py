"""
FastAPI main application for Duplicate Claim Detection Agent.
"""
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from app.api import routes

# Create FastAPI application
app = FastAPI(
    title="Duplicate Claim Detection Agent",
    description="LangChain-powered duplicate claim detection system with vector search",
    version="1.0.0"
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # In production, specify allowed origins
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Include routers
app.include_router(routes.router, prefix="/api", tags=["claims"])


@app.get("/")
async def root():
    """Root endpoint."""
    return {
        "message": "Duplicate Claim Detection Agent API",
        "version": "1.0.0",
        "endpoints": {
            "submit_claim": "POST /api/submit_claim",
            "get_claim": "GET /api/claim/{id}",
            "get_similar_claims": "GET /api/similar_claims/{id}"
        }
    }


@app.get("/health")
async def health_check():
    """Health check endpoint."""
    return {"status": "healthy"}


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000, reload=True)
