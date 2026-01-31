# Pigeon Airfryer RAG API

This project implements a Retrieval Augmented Generation (RAG) API using **FastAPI** and **LangChain**. It scrapes content from the Pigeon Airfryer website, creates an embedding index using **ChromaDB**, and provides an interface to ask questions about the products.

## Features

- **Automated Ingestion**: Scrapes the Pigeon Airfryer page, cleans the content, and builds a vector index.
- **RAG Pipeline**: Semantic search using OpenAI Embeddings and GPT-4o-mini for accurate answers.
using Persistent Vector Database (ChromaDB).
- **API Endpoints**: 
  - Start processing/indexing the data.
  - Ask questions via a RESTful interface.

## Setup & Installation

1. **Prerequisites**: Python 3.10+ and an OpenAI API Key.
2. **Install Dependencies**:
   ```bash
   pip install -r requirements.txt
   ```
3. **Configuration**:
   Ensure your `.env` file is present in the root directory with your `OPENAI_API_KEY`.

## Running the API

Start the server using `uvicorn` (or run the script directly):

```bash
python assignment_api.py
```
*The server runs on `http://127.0.0.1:8000`.*

## API Endpoints

### 1. Initialize / Start Process
**POST** `/start_process`

Triggers the scraping and indexing process.

- **Request Body** (Optional):
  ```json
  {
      "url": "https://stovekraft.com/pigeon/airfryer/",
      "chunk_size": 1000,
      "chunk_overlap": 200
  }
  ```
- **Response**:
  ```json
  {
      "message": "Successfully processed and ingested website data.",
      "document_count": 1,
      "chunk_count": 45
  }
  ```

### 2. Ask a Question
**POST** `/ask`

Asks a question against the indexed knowledge base.

- **Request Body**:
  ```json
  {
      "question": "What preset menus does the air fryer have?"
  }
  ```
- **Response**:
  ```json
  {
      "question": "What preset menus does the air fryer have?",
      "answer": "The air fryer has 8 preset menu functions..."
  }
  ```

## Testing

A test script is provided to verify the implementation:

```bash
python test_assignment.py
```
