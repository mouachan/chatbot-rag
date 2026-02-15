""" Backend for Knowledge Base Chat App with RAG """

import json
import logging
import os
import sys
import asyncio
import tempfile

import httpx
from dotenv import dotenv_values, load_dotenv
from fastapi import FastAPI, HTTPException, UploadFile, File, Form, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import Response
from fastapi.staticfiles import StaticFiles
from starlette.exceptions import HTTPException as StarletteHTTPException

# OpenTelemetry imports
from opentelemetry import trace
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import BatchSpanProcessor
from opentelemetry.exporter.otlp.proto.grpc.trace_exporter import OTLPSpanExporter as OTLPSpanExporterGRPC
from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter as OTLPSpanExporterHTTP
from opentelemetry.instrumentation.fastapi import FastAPIInstrumentor
from opentelemetry.instrumentation.httpx import HTTPXClientInstrumentor
from opentelemetry.sdk.resources import Resource

import chatbot
from helpers import logging_config
from rag_engine import RAGEngine
from document_processor import DocumentProcessor

# Load local env vars if present
load_dotenv()

# Initialize logger
logging_config()
_logger = logging.getLogger(__name__)

# Initialize OpenTelemetry
def init_opentelemetry():
    """Initialize OpenTelemetry tracing"""
    # Get OTLP endpoint from environment, default to None (disabled)
    otlp_endpoint = os.getenv("OTEL_EXPORTER_OTLP_ENDPOINT")

    if otlp_endpoint:
        # Create resource with service name
        resource = Resource.create({
            "service.name": os.getenv("OTEL_SERVICE_NAME", "chatbot-rag"),
            "service.version": os.getenv("OTEL_SERVICE_VERSION", "1.0.0"),
        })

        # Set up tracer provider
        trace.set_tracer_provider(TracerProvider(resource=resource))

        # Choose protocol: gRPC (default) or HTTP
        # Use OTEL_EXPORTER_OTLP_PROTOCOL env var: "grpc" or "http/protobuf"
        protocol = os.getenv("OTEL_EXPORTER_OTLP_PROTOCOL", "grpc").lower()
        insecure = os.getenv("OTEL_EXPORTER_OTLP_INSECURE", "false").lower() == "true"

        if protocol == "http" or protocol == "http/protobuf":
            # Use HTTP exporter (does not support insecure parameter, use http:// or https:// in endpoint)
            otlp_exporter = OTLPSpanExporterHTTP(
                endpoint=otlp_endpoint,
            )
            _logger.info(f"OpenTelemetry initialized with HTTP protocol, endpoint: {otlp_endpoint}")
        else:
            # Use gRPC exporter (default)
            otlp_exporter = OTLPSpanExporterGRPC(
                endpoint=otlp_endpoint,
                insecure=insecure,
            )
            _logger.info(f"OpenTelemetry initialized with gRPC protocol, endpoint: {otlp_endpoint}")

        # Add span processor
        span_processor = BatchSpanProcessor(otlp_exporter)
        trace.get_tracer_provider().add_span_processor(span_processor)
    else:
        _logger.info("OpenTelemetry not configured (OTEL_EXPORTER_OTLP_ENDPOINT not set)")

# Initialize OpenTelemetry before creating the app
init_opentelemetry()

# Get config
config = {
    **dotenv_values(".env"),  # load shared development variables
    **dotenv_values(".env.secret"),  # load sensitive variables
    **os.environ,  # override loaded values with environment variables
}
_logger.info(f"Config loaded...")

# Load configuration from JSON file
config_file = config.get("CONFIG_FILE")
if config_file and os.path.exists(config_file):
    with open(config_file, "r") as file:
        config_data = json.load(file)
        config.update(config_data)
        _logger.info(f"Configuration loaded from {config_file}")
else:
    _logger.warning(f"Config file {config_file} not found or not specified")

# Get LLMs config
llms_config = config.get("llms")

# Initialize Chatbot
chatbot = chatbot.Chatbot(config, _logger)

# Initialize RAG Engine and Document Processor
rag_engine = RAGEngine(config)
doc_processor = DocumentProcessor()

# RAG runtime config (mutable, shared across requests)
rag_runtime_config = {
    "chunk_size": int(config.get("RAG_CHUNK_SIZE", os.getenv("RAG_CHUNK_SIZE", "1000"))),
    "chunk_overlap": int(config.get("RAG_CHUNK_OVERLAP", os.getenv("RAG_CHUNK_OVERLAP", "200"))),
    "top_k": int(config.get("RAG_TOP_K", os.getenv("RAG_TOP_K", "5"))),
    "temperature": float(config.get("RAG_TEMPERATURE", os.getenv("RAG_TEMPERATURE", "0.3"))),
}

# App creation
app = FastAPI()

origins = ["*"]
methods = ["*"]
headers = ["*"]

app.add_middleware(
    CORSMiddleware,
    allow_origins=origins,
    allow_credentials=True,
    allow_methods=methods,
    allow_headers=headers,
)

# Instrument FastAPI and HTTPX with OpenTelemetry
FastAPIInstrumentor.instrument_app(app)
HTTPXClientInstrumentor().instrument()


@app.on_event("startup")
async def startup_event():
    """Initialize RAG engine on startup."""
    try:
        await rag_engine.initialize()
        _logger.info("RAG Engine initialized on startup")
    except Exception as e:
        _logger.error(f"Failed to initialize RAG Engine: {e}")
        _logger.warning("RAG features will be unavailable")


@app.on_event("shutdown")
async def shutdown_event():
    """Clean up RAG engine on shutdown."""
    await rag_engine.close()


# Connection Manager for Websockets
class ConnectionManager:
    def __init__(self):
        self.active_connections: list[WebSocket] = []

    async def connect(self, websocket: WebSocket):
        await websocket.accept()
        self.active_connections.append(websocket)

    def disconnect(self, websocket: WebSocket):
        self.active_connections.remove(websocket)

    async def send_personal_message(self, message: str, websocket: WebSocket):
        await websocket.send_text(message)

    async def broadcast(self, message: str):
        for connection in self.active_connections:
            await connection.send_text(message)


manager = ConnectionManager()

#############################
# API Endpoints definitions #
#############################


# Status
@app.get("/health")
async def health():
    """Basic status"""
    return {"message": "Status:OK"}


@app.get("/api/llms")
async def get_llms():
    """Get llms"""
    return llms_config


async def handle_client_request(websocket: WebSocket, data: dict):
    # Extract RAG params from the client message
    rag_params = {
        "rag_enabled": data.get("rag_enabled", False),
        "temperature": data.get("temperature"),
        "top_k": data.get("top_k", rag_runtime_config["top_k"]),
    }

    async for next_item in chatbot.stream(
        data["model"],
        data["messages"],
        data["language"],
        rag_engine=rag_engine if rag_params["rag_enabled"] else None,
        rag_params=rag_params,
    ):
        answer = json.dumps(next_item)
        await websocket.send_text(answer)


@app.websocket("/ws/query/{client_id}")
async def websocket_endpoint(websocket: WebSocket, client_id: int):
    await manager.connect(websocket)
    try:
        while True:
            data = await websocket.receive_text()
            data = json.loads(data)
            asyncio.create_task(handle_client_request(websocket, data))
    except WebSocketDisconnect:
        manager.disconnect(websocket)
        _logger.info(f"Client {client_id} disconnected")


##############################
# RAG Endpoints              #
##############################


@app.post("/api/rag/ingest/file")
async def rag_ingest_file(
    file: UploadFile = File(...),
    chunk_size: int = Form(None),
    chunk_overlap: int = Form(None),
):
    """Upload and ingest a file for RAG."""
    if not rag_engine.pool:
        raise HTTPException(status_code=503, detail="RAG Engine not initialized")

    effective_chunk_size = chunk_size or rag_runtime_config["chunk_size"]
    effective_chunk_overlap = chunk_overlap or rag_runtime_config["chunk_overlap"]

    # Stream uploaded file to disk to avoid holding it in memory
    import gc
    suffix = os.path.splitext(file.filename)[1] if file.filename else ".txt"
    file_size = 0
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        while True:
            chunk_data = await file.read(1024 * 1024)  # Read 1MB at a time
            if not chunk_data:
                break
            file_size += len(chunk_data)
            tmp.write(chunk_data)
        tmp_path = tmp.name

    try:
        is_pdf = (file.content_type == "application/pdf" or
                  (file.filename and file.filename.lower().endswith(".pdf")))

        if is_pdf:
            # PDF: use Docling + HierarchicalChunker (semantic chunking)
            # Parses and chunks in one step, then frees Docling memory
            chunks = doc_processor.parse_pdf_to_chunks(tmp_path)
            text_length = sum(len(c) for c in chunks)
        else:
            # Other formats: parse then chunk
            text = doc_processor.parse_file(tmp_path, file.content_type)
            if not text or not text.strip():
                raise HTTPException(status_code=400, detail="Could not extract text from file")
            text_length = len(text)
            chunks = doc_processor.chunk_text(text, effective_chunk_size, effective_chunk_overlap)
            del text
            gc.collect()

        if not chunks:
            raise HTTPException(status_code=400, detail="No chunks generated from file")

        _logger.info(f"File '{file.filename}': {text_length} chars, {len(chunks)} chunks")

        # Create document record
        doc_id = await rag_engine.create_document(
            filename=file.filename or "uploaded_file",
            source_type="file",
            mime_type=file.content_type,
            file_size=file_size,
            chunk_size=effective_chunk_size,
            chunk_overlap=effective_chunk_overlap,
        )

        # Ingest chunks in batches (frees each batch after processing)
        count = await rag_engine.ingest_chunks(doc_id, chunks)

        return {
            "document_id": doc_id,
            "filename": file.filename,
            "chunk_count": count,
            "text_length": text_length,
            "status": "completed",
        }
    finally:
        os.unlink(tmp_path)


@app.post("/api/rag/ingest/url")
async def rag_ingest_url(
    url: str = Form(...),
    chunk_size: int = Form(None),
    chunk_overlap: int = Form(None),
):
    """Ingest a document from a URL for RAG."""
    if not rag_engine.pool:
        raise HTTPException(status_code=503, detail="RAG Engine not initialized")

    effective_chunk_size = chunk_size or rag_runtime_config["chunk_size"]
    effective_chunk_overlap = chunk_overlap or rag_runtime_config["chunk_overlap"]

    try:
        # Parse URL content
        text = await doc_processor.parse_url(url)
        if not text or not text.strip():
            raise HTTPException(status_code=400, detail="Could not extract text from URL")

        # Chunk the text
        chunks = doc_processor.chunk_text(text, effective_chunk_size, effective_chunk_overlap)
        if not chunks:
            raise HTTPException(status_code=400, detail="No chunks generated from URL")

        # Create document record
        doc_id = await rag_engine.create_document(
            filename=url.split("/")[-1] or url,
            source_type="url",
            source_url=url,
            mime_type="text/html",
            file_size=len(text),
            chunk_size=effective_chunk_size,
            chunk_overlap=effective_chunk_overlap,
        )

        # Ingest chunks
        count = await rag_engine.ingest_chunks(doc_id, chunks)

        return {
            "document_id": doc_id,
            "url": url,
            "chunk_count": count,
            "text_length": len(text),
            "status": "completed",
        }
    except HTTPException:
        raise
    except Exception as e:
        _logger.error(f"Error ingesting URL {url}: {e}")
        raise HTTPException(status_code=500, detail=f"Error ingesting URL: {str(e)}")


@app.get("/api/rag/documents")
async def rag_list_documents():
    """List all ingested documents."""
    if not rag_engine.pool:
        raise HTTPException(status_code=503, detail="RAG Engine not initialized")
    documents = await rag_engine.list_documents()
    return documents


@app.delete("/api/rag/documents/{document_id}")
async def rag_delete_document(document_id: int):
    """Delete an ingested document and its chunks."""
    if not rag_engine.pool:
        raise HTTPException(status_code=503, detail="RAG Engine not initialized")
    deleted = await rag_engine.delete_document(document_id)
    if not deleted:
        raise HTTPException(status_code=404, detail="Document not found")
    return {"message": "Document deleted", "document_id": document_id}


@app.get("/api/rag/config")
async def rag_get_config():
    """Get current RAG configuration."""
    return rag_runtime_config


@app.post("/api/rag/config")
async def rag_update_config(
    chunk_size: int = Form(None),
    chunk_overlap: int = Form(None),
    top_k: int = Form(None),
    temperature: float = Form(None),
):
    """Update RAG configuration."""
    if chunk_size is not None:
        rag_runtime_config["chunk_size"] = chunk_size
    if chunk_overlap is not None:
        rag_runtime_config["chunk_overlap"] = chunk_overlap
    if top_k is not None:
        rag_runtime_config["top_k"] = top_k
    if temperature is not None:
        rag_runtime_config["temperature"] = temperature
    return rag_runtime_config


# Serve React App (frontend)
class SPAStaticFiles(StaticFiles):
    async def get_response(self, path: str, scope):
        if len(sys.argv) > 1 and sys.argv[1] == "dev":
            # We are in Dev mode, proxy to the React dev server
            async with httpx.AsyncClient() as client:
                response = await client.get(f"http://localhost:9000/{path}")
            return Response(response.text, status_code=response.status_code)
        else:
            try:
                return await super().get_response(path, scope)
            except (HTTPException, StarletteHTTPException) as ex:
                if ex.status_code == 404:
                    return await super().get_response("index.html", scope)
                else:
                    raise ex


app.mount("/", SPAStaticFiles(directory="public", html=True), name="spa-static-files")

# Launch the FastAPI server
if __name__ == "__main__":
    from uvicorn import run

    port = int(os.getenv("PORT", "5000"))
    run("app:app", host="0.0.0.0", port=port)
