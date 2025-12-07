"""
RAG Proxy Server - OpenAI-compatible API that auto-injects RAG context
Sits between Cline and GaussO, automatically enriching queries with relevant documentation
"""
import json
import time
import uuid
from typing import List, Optional, Dict, Any, AsyncGenerator
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import StreamingResponse, JSONResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import httpx

from src.rag_service import RAGService
import config


# Pydantic models for OpenAI-compatible API
class Message(BaseModel):
    role: str
    content: str


class ChatCompletionRequest(BaseModel):
    model: str = "gausso"
    messages: List[Message]
    temperature: Optional[float] = 0.7
    max_tokens: Optional[int] = None
    stream: Optional[bool] = False
    top_p: Optional[float] = 1.0
    frequency_penalty: Optional[float] = 0.0
    presence_penalty: Optional[float] = 0.0


class ChatCompletionChoice(BaseModel):
    index: int
    message: Message
    finish_reason: str


class Usage(BaseModel):
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int


class ChatCompletionResponse(BaseModel):
    id: str
    object: str = "chat.completion"
    created: int
    model: str
    choices: List[ChatCompletionChoice]
    usage: Usage


# Global RAG service instance
rag_service: Optional[RAGService] = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Initialize RAG service on startup."""
    global rag_service
    print("🚀 Initializing RAG Proxy Server...")
    rag_service = RAGService()
    print(f"✅ RAG Service initialized with {rag_service.get_stats()['total_chunks']} chunks")
    print(f"📡 Forwarding to GaussO at: {config.GAUSSO_BASE_URL}")
    yield
    print("👋 Shutting down RAG Proxy Server...")


app = FastAPI(
    title="Local Notebook RAG Proxy",
    description="OpenAI-compatible API proxy with automatic RAG context injection",
    version="1.0.0",
    lifespan=lifespan
)

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


def extract_user_query(messages: List[Message]) -> str:
    """Extract the latest user message for RAG search."""
    for msg in reversed(messages):
        if msg.role == "user":
            return msg.content
    return ""


def inject_rag_context(messages: List[Message], context: str) -> List[Message]:
    """Inject RAG context into the message list."""
    if not context:
        return messages
    
    # Create enhanced system message with context
    system_content = config.RAG_SYSTEM_PREFIX + "\n\n" + context
    
    # Check if there's already a system message
    new_messages = []
    has_system = False
    
    for msg in messages:
        if msg.role == "system":
            # Append context to existing system message
            new_messages.append(Message(
                role="system",
                content=msg.content + "\n\n" + context
            ))
            has_system = True
        else:
            new_messages.append(msg)
    
    # If no system message, add one at the beginning
    if not has_system:
        new_messages.insert(0, Message(role="system", content=system_content))
    
    return new_messages


async def forward_to_gausso(request_data: dict, stream: bool = False) -> Any:
    """Forward the request to GaussO and return response."""
    url = f"{config.GAUSSO_BASE_URL}/chat/completions"
    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {config.GAUSSO_API_KEY}"
    }
    
    async with httpx.AsyncClient(timeout=120.0) as client:
        if stream:
            async with client.stream("POST", url, json=request_data, headers=headers) as response:
                async for chunk in response.aiter_bytes():
                    yield chunk
        else:
            response = await client.post(url, json=request_data, headers=headers)
            if response.status_code != 200:
                raise HTTPException(
                    status_code=response.status_code,
                    detail=f"GaussO error: {response.text}"
                )
            yield response.json()


@app.get("/")
async def root():
    """Health check endpoint."""
    stats = rag_service.get_stats() if rag_service else {}
    return {
        "status": "running",
        "service": "Local Notebook RAG Proxy",
        "rag_enabled": config.RAG_ENABLED,
        "gausso_endpoint": config.GAUSSO_BASE_URL,
        "knowledge_base": {
            "total_chunks": stats.get("total_chunks", 0),
            "sources": len(stats.get("sources", []))
        }
    }


@app.get("/v1/models")
async def list_models():
    """List available models (OpenAI-compatible)."""
    return {
        "object": "list",
        "data": [
            {
                "id": config.GAUSSO_MODEL,
                "object": "model",
                "created": int(time.time()),
                "owned_by": "samsung"
            }
        ]
    }


@app.post("/v1/chat/completions")
async def chat_completions(request: ChatCompletionRequest):
    """
    OpenAI-compatible chat completions endpoint with RAG injection.
    
    Flow:
    1. Extract user query from messages
    2. Search ChromaDB for relevant context
    3. Inject context into messages
    4. Forward to GaussO
    5. Return response
    """
    global rag_service
    
    if not rag_service:
        raise HTTPException(status_code=500, detail="RAG service not initialized")
    
    messages = request.messages
    rag_context = ""
    sources = []
    
    # Step 1 & 2: RAG search if enabled
    if config.RAG_ENABLED and rag_service.get_stats()["total_chunks"] > 0:
        user_query = extract_user_query(messages)
        if user_query:
            rag_result = rag_service.query(user_query, format_for_cline=False)
            if rag_result["status"] == "success":
                rag_context = rag_result["context"]
                sources = rag_result.get("sources", [])
                print(f"📚 RAG found {rag_result['results_count']} relevant chunks for: {user_query[:50]}...")
    
    # Step 3: Inject context
    enhanced_messages = inject_rag_context(messages, rag_context)
    
    # Prepare request for GaussO
    forward_request = {
        "model": request.model,
        "messages": [{"role": m.role, "content": m.content} for m in enhanced_messages],
        "temperature": request.temperature,
        "stream": request.stream,
    }
    
    if request.max_tokens:
        forward_request["max_tokens"] = request.max_tokens
    
    # Step 4 & 5: Forward to GaussO and return response
    if request.stream:
        async def stream_generator():
            async for chunk in forward_to_gausso(forward_request, stream=True):
                yield chunk
        
        return StreamingResponse(
            stream_generator(),
            media_type="text/event-stream"
        )
    else:
        async for response in forward_to_gausso(forward_request, stream=False):
            # Add source information to response
            if sources and isinstance(response, dict):
                response["_rag_sources"] = sources
            return JSONResponse(content=response)


@app.get("/rag/stats")
async def rag_stats():
    """Get RAG knowledge base statistics."""
    if not rag_service:
        raise HTTPException(status_code=500, detail="RAG service not initialized")
    return rag_service.get_stats()


@app.post("/rag/toggle")
async def toggle_rag(enabled: bool):
    """Enable or disable RAG injection."""
    config.RAG_ENABLED = enabled
    return {"rag_enabled": config.RAG_ENABLED}


if __name__ == "__main__":
    import uvicorn
    print(f"""
╔══════════════════════════════════════════════════════════════╗
║           Local Notebook RAG Proxy Server                    ║
╠══════════════════════════════════════════════════════════════╣
║  Proxy URL:    http://{config.PROXY_HOST}:{config.PROXY_PORT}/v1              ║
║  GaussO:       {config.GAUSSO_BASE_URL:<40} ║
║  RAG Enabled:  {str(config.RAG_ENABLED):<40} ║
╚══════════════════════════════════════════════════════════════╝

Configure Cline to use:
  Base URL: http://{config.PROXY_HOST}:{config.PROXY_PORT}/v1
  API Key:  not-needed
""")
    uvicorn.run(
        app,
        host=config.PROXY_HOST,
        port=config.PROXY_PORT,
        log_level="info"
    )
