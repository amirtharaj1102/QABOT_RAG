import os
import logging
import shutil
from typing import List, Optional

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from dotenv import load_dotenv

# LangChain Imports - implementing RAG pipeline components
from langchain_community.document_loaders import WebBaseLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_community.vectorstores import Chroma
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough

# ==============================================================================
# Configuration & Setup
# ==============================================================================

# Load environment variables (API keys, etc.) from .env file
load_dotenv()

# Configure logging to track the application's state and errors
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)

# Initialize FastAPI application
app = FastAPI(
    title="Pigeon Airfryer RAG API",
    description="API to ingest website data and answer questions using RAG (Retrieval Augmented Generation).",
    version="1.0.0"
)

# Constants
CHROMA_DB_DIR = "./assignment_chroma_db"
TARGET_URL = "https://stovekraft.com/pigeon/airfryer/"
LLM_MODEL = "gpt-4o-mini"  # Using a cost-effective yet capable model

# ==============================================================================
# Data Models (Pydantic)
# ==============================================================================

class ProcessRequest(BaseModel):
    """
    Request model for starting the ingestion process.
    Allows overriding the URL if needed, defaults to the assignment target.
    """
    url: str = TARGET_URL
    chunk_size: int = 1000
    chunk_overlap: int = 200

class ProcessResponse(BaseModel):
    message: str
    document_count: int
    chunk_count: int

class QuestionRequest(BaseModel):
    """
    Request model for asking a question.
    """
    question: str

class AnswerResponse(BaseModel):
    question: str
    answer: str
    sources: Optional[List[str]] = None

# ==============================================================================
# Core Interface / RAG Logic
# ==============================================================================

def ingest_data(url: str, chunk_size: int, chunk_overlap: int):
    """
    Orchestrates the data ingestion pipeline:
    1. Load data from the specified URL using WebBaseLoader.
    2. Split the text into manageable chunks for embedding.
    3. Generate embeddings and store them in the Vector Database (Chroma).
    """
    try:
        logger.info(f"Starting ingestion for URL: {url}")
        
        # 1. Load Documents
        # Using WebBaseLoader to scrape the webpage content
        loader = WebBaseLoader(url)
        documents = loader.load()
        logger.info(f"Loaded {len(documents)} document(s) from source.")

        # Post-process: Clean up excessive newlines/whitespace
        for doc in documents:
            doc.page_content = " ".join(doc.page_content.split())

        # 2. Text Splitting
        # RecursiveCharacterTextSplitter is chosen for its ability to preserve semantic structure
        # by trying different separators in order.
        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            separators=["\n\n", "\n", ". ", " ", ""]
        )
        chunks = text_splitter.split_documents(documents)
        logger.info(f"Generated {len(chunks)} text chunks.")

        # 3. Vector Store Creation
        # We perform a clean slate approach here for the assignment.
        # On Windows, open files might prevent deletion, so we handle that gracefully.
        if os.path.exists(CHROMA_DB_DIR):
            logger.info("Attempting to remove existing vector store...")
            try:
                shutil.rmtree(CHROMA_DB_DIR)
            except OSError as e:
                logger.warning(f"Could not delete existing DB directory (likely locked): {e}. Proceeding to append/update.")

        # Initialize Embeddings
        embeddings = OpenAIEmbeddings()

        # Create and persist the Vector Store
        vectorstore = Chroma.from_documents(
            documents=chunks,
            embedding=embeddings,
            persist_directory=CHROMA_DB_DIR
        )
        
        logger.info("Data successfully stored in ChromaDB.")
        return len(documents), len(chunks)

    except Exception as e:
        logger.error(f"Error during ingestion: {str(e)}")
        raise e

def get_rag_chain():
    """
    Re-initializes the RAG chain components.
    This is called per-request or lazily to ensure it connects to the existing DB.
    """
    # Verify DB existence
    if not os.path.exists(CHROMA_DB_DIR):
        raise FileNotFoundError("Vector database not found. Please run the initialization endpoint first.")

    # Load Vector Store
    embeddings = OpenAIEmbeddings()
    vectorstore = Chroma(persist_directory=CHROMA_DB_DIR, embedding_function=embeddings)
    
    # Create Retriever
    # retrieving top 6 relevant chunks to increase context availability
    retriever = vectorstore.as_retriever(search_kwargs={"k": 6})

    # Initialize LLM
    llm = ChatOpenAI(model=LLM_MODEL, temperature=0.1)

    # Clean Prompt Template
    # We Instruct the model to be a helpful assistant for Pigeon Airfryers
    template = """You are a helpful assistant knowledgeable about Pigeon Airfryers.
    Use the following pieces of retrieved context to answer the question.
    If you don't know the answer, just say that you don't know. 
    Keep the answer concise and helpful.

    Context:
    {context}

    Question: {question}

    Answer:"""
    
    prompt = ChatPromptTemplate.from_template(template)

    def format_docs(docs):
        return "\n\n".join(doc.page_content for doc in docs)

    # Construct the Chain using LCEL (LangChain Expression Language)
    rag_chain = (
        {"context": retriever | format_docs, "question": RunnablePassthrough()}
        | prompt
        | llm
        | StrOutputParser()
    )
    
    return rag_chain

# ==============================================================================
# API Endpoints
# ==============================================================================

@app.post("/start_process", response_model=ProcessResponse)
async def start_process(request: ProcessRequest):
    """
    Endpoint 1: Start the Process
    Triggers the scraping and ingestion of data from the website.
    """
    try:
        logger.info("Received request to start process.")
        doc_count, chunk_count = ingest_data(request.url, request.chunk_size, request.chunk_overlap)
        
        return ProcessResponse(
            message="Successfully processed and ingested website data.",
            document_count=doc_count,
            chunk_count=chunk_count
        )
    except Exception as e:
        logger.error(f"Failed to process data: {e}")
        raise HTTPException(status_code=500, detail=f"Internal Server Error: {str(e)}")

@app.post("/ask", response_model=AnswerResponse)
async def accept_questions(request: QuestionRequest):
    """
    Endpoint 2: Accept Questions
    Accepts a user question, retrieves relevant context, and generates an answer.
    """
    try:
        logger.info(f"Received question: {request.question}")
        
        # Initialize chain dynamically to ensure it picks up the latest DB
        try:
            chain = get_rag_chain()
        except FileNotFoundError:
            raise HTTPException(status_code=400, detail="Knowledge base not initialized. Please call /start_process first.")

        # Invoke the chain
        response_text = chain.invoke(request.question)
        
        return AnswerResponse(
            question=request.question,
            answer=response_text
        )
        
    except HTTPException as he:
        raise he
    except Exception as e:
        logger.error(f"Error generating answer: {e}")
        raise HTTPException(status_code=500, detail=f"Error generating answer: {str(e)}")

# ==============================================================================
# Application Entry Point
# ==============================================================================
if __name__ == "__main__":
    import uvicorn
    # Run the server on localhost:8000
    print("Starting Server...")
    print("Documentation available at http://127.0.0.1:8000/docs")
    uvicorn.run(app, host="127.0.0.1", port=8000)
