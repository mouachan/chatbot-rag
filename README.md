# EU Chatbot - RAG-Augmented Multimodal Chatbot

A multimodal chatbot with Retrieval-Augmented Generation (RAG) capabilities, deployed on OpenShift. The application ingests documents (e.g. the EU AI Act), chunks and embeds them into a PostgreSQL pgvector database, then uses them to augment LLM responses with relevant context and source citations.

## Table of Contents

- [Features](#features)
- [Architecture](#architecture)
- [Project Structure](#project-structure)
- [Prerequisites](#prerequisites)
- [Local Development](#local-development)
- [Run with Docker Compose](#run-with-docker-compose)
- [Container Image Build](#container-image-build)
- [Deployment on OpenShift](#deployment-on-openshift)
  - [1. Create the Namespace](#1-create-the-namespace)
  - [2. Deploy the Models (LLM & Embedding)](#2-deploy-the-models-llm--embedding)
  - [3. Create the Application Secret](#3-create-the-application-secret)
  - [4. Deploy with Helm](#4-deploy-with-helm)
- [Tekton RAG Ingestion Pipeline](#tekton-rag-ingestion-pipeline)
  - [Pipeline Overview](#pipeline-overview)
  - [Pipeline Parameters](#pipeline-parameters)
  - [Running the Pipeline Manually](#running-the-pipeline-manually)
- [Testing](#testing)
- [Configuration Reference](#configuration-reference)

---

## Features

- **Multimodal Chat**: Supports text and image inputs (camera capture, file upload)
- **RAG (Retrieval-Augmented Generation)**: Toggle RAG on/off at runtime to augment LLM responses with document context
- **Source Citations**: Displays the RAG sources used to generate each answer, with relevance scores
- **Embedding Model Display**: Shows which embedding model was used for retrieval
- **Configurable RAG Parameters**: Adjust chunk size, chunk overlap, top-K results, and temperature via the UI
- **Document Upload**: Upload PDF, DOCX, HTML, or TXT files directly through the UI for ingestion (PDF parsing via [Docling](https://github.com/docling-project/docling) with pypdfium2 backend)
- **Tekton Pipeline Ingestion**: Automated document ingestion pipeline (fetch, parse with Docling, chunk, embed, store)
- **Multilingual UI**: Supports 6 languages (English, French, German, Spanish, Chinese, Japanese)
- **Dark/Light Theme**: Automatic theme detection with manual toggle
- **OpenTelemetry**: Optional tracing and observability integration

![EU Chatbot - RAG with sources and embedding model](docs/eu-chatbot-rag-screenshot.png)

## Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                        OpenShift Cluster                        │
│                                                                 │
│  ┌─────────────────────────────────────────────────────────┐    │
│  │                  Namespace: chatbot-rag                  │    │
│  │                                                         │    │
│  │  ┌──────────────┐     ┌──────────────────────────────┐  │    │
│  │  │  PostgreSQL   │     │        EU Chatbot App        │  │    │
│  │  │  + pgvector   │◄────│  (FastAPI + React frontend)  │  │    │
│  │  │              │     │                              │  │    │
│  │  │  - documents  │     │  - Chatbot (LLM client)     │  │    │
│  │  │  - chunks     │     │  - RAG Engine (pgvector)    │  │    │
│  │  │  - embeddings │     │  - Document Processor       │  │    │
│  │  └──────────────┘     └──────────┬───────────────────┘  │    │
│  │         ▲                        │                      │    │
│  │         │              ┌─────────┴─────────┐            │    │
│  │         │              │                   │            │    │
│  │  ┌──────┴───────┐     ▼                   ▼            │    │
│  │  │   Tekton     │  ┌────────────┐  ┌──────────────┐    │    │
│  │  │   Pipeline   │  │ Embedding  │  │     LLM      │    │    │
│  │  │              │  │   Model    │  │    Model     │    │    │
│  │  │ fetch-doc    │  │ (vLLM)     │  │ (vLLM)      │    │    │
│  │  │ parse-docling│  │            │  │             │    │    │
│  │  │ init-db      │  │ gemma-300m │  │ llama-3.3   │    │    │
│  │  │ chunk-embed  │  │ :8080/v1   │  │ 70b-instruct│    │    │
│  │  └──────────────┘  └────────────┘  └──────────────┘    │    │
│  └─────────────────────────────────────────────────────────┘    │
└─────────────────────────────────────────────────────────────────┘
```

### Components

| Component | Description |
|-----------|-------------|
| **EU Chatbot App** | FastAPI backend serving the React frontend, WebSocket-based chat, RAG engine |
| **PostgreSQL + pgvector** | Vector database storing document chunks and their embeddings |
| **Embedding Model** | `embeddinggemma-300m` served via vLLM, generates 768-dimensional embeddings |
| **LLM Model** | `llama-3.3-70b-instruct` served via vLLM, generates chat responses |
| **Tekton Pipeline** | 4-task pipeline for automated document ingestion |

### Database Schema

The application uses a normalized schema with two tables:

```sql
-- Documents table (metadata)
CREATE TABLE documents (
    id SERIAL PRIMARY KEY,
    filename VARCHAR(500) NOT NULL,
    source_type VARCHAR(50) NOT NULL,    -- 'upload', 'tekton-pipeline'
    source_url TEXT,
    chunk_count INTEGER DEFAULT 0,
    chunk_size INTEGER,
    chunk_overlap INTEGER,
    ingested_at TIMESTAMP WITH TIME ZONE DEFAULT NOW(),
    status VARCHAR(50) DEFAULT 'processing'
);

-- Chunks table (content + embeddings, FK to documents)
CREATE TABLE chunks (
    id SERIAL PRIMARY KEY,
    document_id INTEGER REFERENCES documents(id) ON DELETE CASCADE,
    chunk_index INTEGER NOT NULL,
    content TEXT NOT NULL,
    embedding vector(768),
    metadata JSONB DEFAULT '{}'::jsonb,
    created_at TIMESTAMP WITH TIME ZONE DEFAULT NOW()
);
```

## Project Structure

```
chatbot-rag/
├── app/
│   ├── Containerfile                  # Multi-stage build (Node.js + Python)
│   ├── backend/
│   │   ├── app.py                     # FastAPI application, WebSocket chat endpoint
│   │   ├── chatbot.py                 # LLM client (OpenAI-compatible API)
│   │   ├── rag_engine.py              # RAG engine (pgvector search, embedding, context)
│   │   ├── document_processor.py      # PDF/DOCX/HTML/TXT parsing for uploads
│   │   ├── config.json                # LLM configuration (endpoints, models)
│   │   └── requirements.txt
│   └── frontend/
│       ├── src/
│       │   ├── app/components/
│       │   │   ├── Chat/
│       │   │   │   ├── Chat.tsx           # Main chat page
│       │   │   │   ├── ChatAnswer.tsx     # Message rendering, sources display
│       │   │   │   ├── RagSettings.tsx    # RAG parameters panel
│       │   │   │   └── classes.tsx        # TypeScript interfaces
│       │   │   └── AppLayout/
│       │   │       └── AppLayout.tsx      # App shell, theme, navigation
│       │   └── app/assets/bgimages/
│       │       └── eu-flag.svg            # EU flag logo
│       └── public/locales/
│           ├── en/translation.json
│           ├── fr/translation.json
│           ├── de/translation.json
│           ├── es/translation.json
│           ├── cn/translation.json
│           └── jp/translation.json
├── helm/chatbot-rag/
│   ├── Chart.yaml
│   ├── values.yaml                        # All configurable values
│   └── templates/
│       ├── app/                           # Deployment, Service, Route
│       ├── database/                      # PostgreSQL Deployment, PVC, ConfigMap, Secret
│       ├── tekton/                        # Pipeline, Tasks, PipelineRun, PVC
│       ├── jobs/                          # One-shot ingestion Job
│       └── models/                        # LLM & Embedding model (KServe/vLLM)
└── README.md
```

## Prerequisites

- **OpenShift** cluster (4.14+) with:
  - Tekton Pipelines operator installed
  - GPU nodes for model serving (optional if models are already deployed)
- **CLI tools**: `oc`, `helm`, `podman` (or `docker`)
- **Models already deployed** (or deploy them via Helm):
  - LLM: `llama-3.3-70b-instruct` (vLLM)
  - Embedding: `embeddinggemma-300m` (vLLM)

## Local Development

### Backend

```bash
cd app/backend
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt

# Configure environment
cp .env.example .env
# Edit .env with your database and model endpoints

python app.py
```

### Frontend

```bash
cd app/frontend
npm ci
npm run start:dev
```

The frontend dev server proxies API requests to the backend on port 5000.

## Run with Docker Compose

The easiest way to test the full stack locally (app + database). You only need an LLM and an embedding model accessible via OpenAI-compatible API.

### Prerequisites

- Docker or Podman with `docker-compose` / `podman-compose`
- An LLM endpoint (e.g. Ollama, vLLM, or an OpenAI-compatible API)
- An embedding endpoint (e.g. vLLM serving `embeddinggemma-300m`, or OpenAI API)

### 1. Configure your LLM endpoint

Edit `app/backend/config.json` with your LLM endpoint:

```json
{
    "llms": [
        {
            "name": "my-model",
            "inference_endpoint": "http://host.docker.internal:11434/v1",
            "api_key": "dummy",
            "model_name": "llama3",
            "max_tokens": 1200,
            "temperature": 0.0,
            "supports_vision": false
        }
    ]
}
```

### 2. Start the stack

```bash
# Set your embedding endpoint (optional, defaults to host.docker.internal:8080)
export EMBEDDING_ENDPOINT=http://host.docker.internal:8080/v1
export EMBEDDING_MODEL=embeddinggemma-300m

# Start PostgreSQL + chatbot-rag
docker-compose up -d
```

The app is available at http://localhost:5000.

### 3. Ingest a document

You can ingest documents in two ways:

- **Via the UI**: Toggle RAG ON, then upload a PDF/DOCX/HTML/TXT file directly in the chat
- **Via the Tekton pipeline** (on OpenShift): Automated ingestion from a URL (fetch, parse with Docling, chunk, embed, store)

### 4. Stop

```bash
docker-compose down        # Stop containers (data persists in pgdata volume)
docker-compose down -v     # Stop and delete data
```

## Container Image Build

The application uses a multi-stage Containerfile:
1. **Stage 1**: Builds the React frontend with Node.js 18
2. **Stage 2**: Sets up the Python 3.11 backend and copies the built frontend

```bash
# Build for linux/amd64 (required for OpenShift)
podman build --platform linux/amd64 \
  -t quay.io/mouachan/chatbot-rag:latest \
  -f app/Containerfile app/

# Push to registry
podman push quay.io/mouachan/chatbot-rag:latest
```

## Deployment on OpenShift

### 1. Create the Namespace

```bash
oc create namespace chatbot-rag
```

### 2. Deploy the Models (LLM & Embedding)

If your models are **already deployed**, skip this step and set `deploy.llm=false` and `deploy.embedding=false` in the Helm values.

If you need to deploy them:

```bash
helm install chatbot-rag helm/chatbot-rag \
  -n chatbot-rag \
  --set deploy.llm=true \
  --set deploy.embedding=true \
  --set embedding.hfToken=YOUR_HF_TOKEN
```

### 3. Create the Application Secret

The application requires a `config.json` with LLM endpoint configuration:

```bash
# Edit app/backend/config.json with your LLM endpoint
oc create secret generic chatbot-rag \
  --from-file=config.json=app/backend/config.json \
  -n chatbot-rag
```

**`config.json` format:**

```json
{
    "system_template": "You are a helpful assistant...",
    "llms": [
        {
            "name": "llama-3-3-70b",
            "inference_endpoint": "https://<your-llm-route>/v1",
            "api_key": "dummy",
            "model_name": "llama-3-3-70b-instruct-quantized-w8a8",
            "max_tokens": 1200,
            "temperature": 0.0,
            "top_p": 0.9,
            "supports_vision": true
        }
    ]
}
```

### 4. Deploy with Helm

**Deploy app + database + Tekton pipeline** (models already deployed):

```bash
helm install chatbot-rag helm/chatbot-rag \
  -n chatbot-rag \
  --set deploy.llm=false \
  --set deploy.embedding=false \
  --set deploy.tektonPipeline=true
```

**Deploy app + database only** (no Tekton, ingest documents via UI upload):

```bash
helm install chatbot-rag helm/chatbot-rag \
  -n chatbot-rag \
  --set deploy.llm=false \
  --set deploy.embedding=false
```

**Verify deployment:**

```bash
oc get pods -n chatbot-rag
oc get route -n chatbot-rag
```

### Helm Deployment Toggles

| Toggle | Default | Description |
|--------|---------|-------------|
| `deploy.application` | `true` | Chatbot application |
| `deploy.database` | `true` | PostgreSQL + pgvector |
| `deploy.tektonPipeline` | `false` | Tekton ingestion pipeline |
| `deploy.ingestionJob` | `false` | One-shot Kubernetes Job ingestion |
| `deploy.llm` | `false` | LLM model (llama-3.3-70b) |
| `deploy.embedding` | `false` | Embedding model (gemma-300m) |

## Tekton RAG Ingestion Pipeline

### Pipeline Overview

The Tekton pipeline automates document ingestion in 4 tasks:

```
fetch-document ──┬──► parse-with-docling ──┬──► chunk-embed-store
                 │                         │
                 └──► init-db ─────────────┘
```

| Task | Description | Image |
|------|-------------|-------|
| **fetch-document** | Downloads the document from a URL and saves it as `input.html` | `registry.access.redhat.com/ubi9/ubi-minimal` |
| **parse-with-docling** | Parses HTML to Markdown using [Docling](https://github.com/docling-project/docling) | `quay.io/docling-project/docling-serve-cpu` |
| **init-db** | Creates pgvector extension, `documents` and `chunks` tables, grants privileges (runs as postgres admin) | `postgresql-15-pgvector-c9s` |
| **chunk-embed-store** | Chunks the markdown, generates embeddings via the embedding API, stores everything in pgvector | `python:3.11-slim` (self-contained inline script) |

`init-db` and `parse-with-docling` run **in parallel** after `fetch-document`. `chunk-embed-store` waits for both to complete.

### Pipeline Parameters

| Parameter | Default | Description |
|-----------|---------|-------------|
| `document-url` | *(required)* | URL of the document to ingest |
| `document-name` | `EU AI Act (Regulation 2024/1689)` | Document name for metadata |
| `chunk-size` | `1000` | Chunk size in characters |
| `chunk-overlap` | `200` | Overlap between chunks |
| `embedding-endpoint` | *(required)* | Embedding API endpoint URL |
| `embedding-model` | `embeddinggemma-300m` | Embedding model name |
| `embedding-api-key` | `dummy` | Embedding API key |
| `embedding-dimensions` | `""` (model default) | Override embedding dimensions |
| `embedding-dim` | `768` | Vector column dimension in the database |

### Running the Pipeline Manually

When `deploy.tektonPipeline=true`, the pipeline runs automatically on `helm install`/`upgrade` (via Helm hooks). To re-run it manually:

```bash
# Delete the previous PipelineRun
oc delete pipelinerun rag-ingestion-pipeline-run -n chatbot-rag

# Create a new PipelineRun
cat <<EOF | oc apply -n chatbot-rag -f -
apiVersion: tekton.dev/v1
kind: PipelineRun
metadata:
  name: rag-ingestion-pipeline-run
spec:
  pipelineRef:
    name: rag-ingestion-pipeline
  params:
    - name: document-url
      value: "https://example.com/your-document"
    - name: document-name
      value: "My Document"
    - name: embedding-endpoint
      value: "http://<your-embedding-service>:8080/v1"
    - name: embedding-model
      value: "<your-embedding-model>"
    - name: embedding-dim
      value: "768"
  workspaces:
    - name: shared-workspace
      persistentVolumeClaim:
        claimName: rag-ingestion-pipeline-workspace
EOF
```

**Monitor the pipeline:**

```bash
# Watch task pods
oc get pods -n chatbot-rag -w

# Check task logs
oc logs <pod-name> -n chatbot-rag
```

## Testing

### 1. Verify Deployment

```bash
# Check all pods are running
oc get pods -n chatbot-rag

# Expected output:
# chatbot-rag-xxx    1/1  Running    0  ...
# postgresql-xxx     1/1  Running    0  ...
```

### 2. Verify Database

```bash
# Check documents table
oc exec <postgresql-pod> -n chatbot-rag -- bash -c \
  "PGPASSWORD='\$POSTGRES_PASSWORD' psql -U chatbot_user -d chatbot_rag \
  -c \"SELECT id, filename, chunk_count, status FROM documents;\""

# Check chunks count
oc exec <postgresql-pod> -n chatbot-rag -- bash -c \
  "PGPASSWORD='\$POSTGRES_PASSWORD' psql -U chatbot_user -d chatbot_rag \
  -c \"SELECT COUNT(*) FROM chunks;\""
```

### 3. Access the Application

```bash
# Get the route URL
oc get route chatbot-rag -n chatbot-rag -o jsonpath='{.spec.host}'
```

Open the URL in a browser (HTTPS).

### 4. Test RAG

1. Open the chatbot UI
2. Toggle **RAG ON** in the settings panel
3. Ask a question about the ingested document, for example:
   > What are the prohibited AI practices under the EU AI Act?
4. Verify:
   - The response includes specific information from the EU AI Act
   - **Sources** are displayed in an expandable section below the answer
   - Each source shows a content excerpt and a relevance score
   - The **Embedding model** name (`embeddinggemma-300m`) is displayed in the sources section
5. Toggle **RAG OFF** and ask the same question to compare the response (generic LLM knowledge vs. document-grounded)

### 5. Test Document Upload

1. Toggle **RAG ON**
2. Click the upload button in the chat input area
3. Upload a PDF, DOCX, HTML, or TXT file
4. The document is chunked, embedded, and stored in the database
5. Ask questions about the uploaded document

## Configuration Reference

### Embedding Configuration

| Value | Description |
|-------|-------------|
| `application.embedding.endpoint` | Embedding API base URL (e.g. `http://<embedding-service>:8080/v1`) |
| `application.embedding.model` | Model name (must match the served model name) |
| `application.embedding.dim` | Vector dimension for the database column (768 for gemma-300m) |
| `application.embedding.apiDimensions` | Dimensions override for the API call (empty = model default) |

### RAG Configuration

| Value | Description |
|-------|-------------|
| `application.rag.chunkSize` | Default chunk size in characters (1000) |
| `application.rag.chunkOverlap` | Default overlap between chunks (200) |
| `application.rag.topK` | Number of top results to retrieve (5) |
| `application.rag.temperature` | LLM temperature for RAG responses (0.3) |

### Database Configuration

| Value | Description |
|-------|-------------|
| `database.image` | PostgreSQL + pgvector container image |
| `database.dbName` | Database name (`chatbot_rag`) |
| `database.user` | Application database user |
| `database.password` | Database password |
| `database.storage.size` | PVC size for database storage (10Gi) |

---

**PoC App by [mouachan](https://github.com/mouachan)** | [Source](https://github.com/mouachan/chatbot-rag)
