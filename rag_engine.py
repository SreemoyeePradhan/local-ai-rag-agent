import os
import shutil
import datetime
import subprocess
import glob
import re
import requests
import chromadb
import gc  # add this to your imports at the top of the file
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer
from google import genai
from dotenv import load_dotenv

load_dotenv()

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
PERSIST_DIR = "./storage"
DATA_DIR = "./KB"
MODELS_DIR = "./models"
CHROMA_PATH = os.path.join(PERSIST_DIR, "chroma_db")
COLLECTION_NAME = "pdf_knowledge_base"

# Sub-chunking parameters (all-MiniLM-L6-v2 has a 256-token context window,
# so long pages are split further to avoid silent truncation during embedding)
CHUNK_SIZE = 1000          # characters per sub-chunk
CHUNK_OVERLAP = 150        # overlap between consecutive sub-chunks

# Ensure directories exist
os.makedirs(DATA_DIR, exist_ok=True)
os.makedirs(MODELS_DIR, exist_ok=True)
os.makedirs(PERSIST_DIR, exist_ok=True)

# Global instances (lazy-loaded singletons)
_embedding_model = None
_chroma_client = None
_collection = None


# ---------------------------------------------------------------------------
# Model / DB initialization
# ---------------------------------------------------------------------------
def get_embedding_model():
    global _embedding_model
    if _embedding_model is None:
        print("Loading Embedding Model...")
        _embedding_model = SentenceTransformer("all-MiniLM-L6-v2", cache_folder=MODELS_DIR)
    return _embedding_model


def get_db_collection():
    global _chroma_client, _collection
    if _chroma_client is None:
        _chroma_client = chromadb.PersistentClient(path=CHROMA_PATH)
        _collection = _chroma_client.get_or_create_collection(name=COLLECTION_NAME)
    return _collection


def has_indexed_data():
    """Returns True if the knowledge base currently contains any indexed chunks."""
    try:
        return get_db_collection().count() > 0
    except Exception:
        return False


# ---------------------------------------------------------------------------
# File handling
# ---------------------------------------------------------------------------
def save_uploaded_file(uploaded_file):
    """Saves uploaded file to KB directory with timestamp."""
    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    filename = f"{timestamp}_{uploaded_file.name}"
    file_path = os.path.join(DATA_DIR, filename)
    with open(file_path, "wb") as f:
        f.write(uploaded_file.getbuffer())
    return file_path


# ---------------------------------------------------------------------------
# PDF processing + chunking
# ---------------------------------------------------------------------------
def _split_text(text, chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP):
    """Split a long string into overlapping chunks by character count."""
    text = text.strip()
    if len(text) <= chunk_size:
        return [text]

    chunks = []
    start = 0
    text_length = len(text)
    while start < text_length:
        end = min(start + chunk_size, text_length)
        piece = text[start:end].strip()
        if piece:
            chunks.append(piece)
        if end == text_length:
            break
        start = end - chunk_overlap
    return chunks


def process_pdf(file_path):
    """Extracts text from a PDF, page by page, then sub-chunks long pages
    so no content is silently truncated during embedding."""
    reader = PdfReader(file_path)
    text_chunks = []
    file_name = os.path.basename(file_path)

    for i, page in enumerate(reader.pages):
        text = page.extract_text()
        if not text:
            continue

        page_num = i + 1
        sub_chunks = _split_text(text)

        for j, sub_text in enumerate(sub_chunks):
            chunk = {
                "id": f"{file_name}_p{page_num}_c{j}",
                "text": sub_text,
                "metadata": {
                    "source": file_name,
                    "page": page_num,
                },
            }
            text_chunks.append(chunk)

    return text_chunks


# ---------------------------------------------------------------------------
# Indexing
# ---------------------------------------------------------------------------
def build_index():
    """Reads all PDFs in KB, creates embeddings, and rebuilds the Vector DB
    from scratch (avoids duplicate entries on re-ingestion)."""
    global _chroma_client, _collection

    get_db_collection()  # ensures _chroma_client is initialized

    try:
        _chroma_client.delete_collection(COLLECTION_NAME)
    except Exception as e:
        print(f"No existing collection to delete (safe to ignore): {e}")

    _collection = _chroma_client.get_or_create_collection(COLLECTION_NAME)
    collection = _collection
    model = get_embedding_model()

    pdf_files = glob.glob(os.path.join(DATA_DIR, "*.pdf"))
    all_chunks = []

    for pdf_file in pdf_files:
        try:
            chunks = process_pdf(pdf_file)
            all_chunks.extend(chunks)
        except Exception as e:
            print(f"Failed to process {pdf_file}: {e}")

    if not all_chunks:
        return "No documents found."

    texts = [chunk["text"] for chunk in all_chunks]
    ids = [chunk["id"] for chunk in all_chunks]
    metadatas = [chunk["metadata"] for chunk in all_chunks]

    print(f"Generating embeddings for {len(texts)} chunks...")
    embeddings = model.encode(texts, show_progress_bar=False).tolist()

    print("Storing in ChromaDB...")
    collection.add(
        documents=texts,
        embeddings=embeddings,
        metadatas=metadatas,
        ids=ids,
    )
    return f"Index built successfully — {len(texts)} chunks from {len(pdf_files)} document(s)."


def clear_data():
    """Clears physical files and DB, and forces ChromaDB to release its
    internal file handles first (required on Windows, where open files
    cannot be deleted while still locked by another process/handle)."""
    global _chroma_client, _collection

    # Drop our references first
    _chroma_client = None
    _collection = None

    # ChromaDB caches client instances internally, independent of our own
    # variables above. This clears that internal cache so the underlying
    # SQLite/index file handles actually get released.
    try:
        from chromadb.api.client import SharedSystemClient
        SharedSystemClient.clear_system_cache()
    except Exception as e:
        print(f"Could not clear Chroma system cache (safe to ignore): {e}")

    # Force garbage collection so any remaining open file handles close
    # before we try to delete the folder.
    gc.collect()

    if os.path.exists(PERSIST_DIR):
        try:
            shutil.rmtree(PERSIST_DIR)
        except PermissionError as e:
            print(f"Could not fully delete {PERSIST_DIR}: {e}")
            # Fall back to deleting what we can; leftover files will be
            # overwritten/ignored the next time the app builds an index.
            shutil.rmtree(PERSIST_DIR, ignore_errors=True)

    if os.path.exists(DATA_DIR):
        for filename in os.listdir(DATA_DIR):
            file_path = os.path.join(DATA_DIR, filename)
            try:
                os.unlink(file_path)
            except OSError as e:
                print(f"Could not delete {file_path}: {e}")

    os.makedirs(PERSIST_DIR, exist_ok=True)

# ---------------------------------------------------------------------------
# LLM providers
# ---------------------------------------------------------------------------
def query_gemini(prompt, api_key, model_name="gemini-2.0-flash"):
    if not api_key:
        raise RuntimeError(
            "GOOGLE_API_KEY is not set. Add it to your .env file to use Gemini."
        )
    client = genai.Client(api_key=api_key)
    response = client.models.generate_content(
        model=model_name,
        contents=prompt,
    )
    return response.text


def _ollama_model_available(model_name):
    """Check whether a model is already pulled locally in Ollama."""
    try:
        resp = requests.post(
            "http://localhost:11434/api/show",
            json={"model": model_name},
            timeout=5,
        )
        return resp.status_code == 200
    except requests.exceptions.RequestException:
        return False


def query_ollama(prompt, model_name="llama3"):
    if not _ollama_model_available(model_name):
        raise RuntimeError(
            f"Ollama model '{model_name}' is not available. "
            f"Make sure Ollama is running (`ollama serve`) and the model is "
            f"pulled (`ollama pull {model_name}`)."
        )

    url = "http://localhost:11434/api/generate"
    data = {
        "model": model_name,
        "prompt": prompt,
        "stream": False,
    }
    try:
        response = requests.post(url, json=data, timeout=180)
    except requests.exceptions.ConnectionError:
        raise RuntimeError(
            "Could not connect to Ollama at http://localhost:11434. "
            "Make sure `ollama serve` is running."
        )

    if response.status_code == 200:
        return response.json()["response"]
    else:
        raise RuntimeError(f"Error from Ollama: {response.text}")


def _generate_with_active_provider(prompt):
    """Route a prompt to whichever provider is configured in .env."""
    provider = os.getenv("LLM_PROVIDER", "Gemini")

    if provider == "Gemini":
        api_key = os.getenv("GOOGLE_API_KEY")
        model_name = os.getenv("GEMINI_MODEL", "gemini-2.0-flash")
        return query_gemini(prompt, api_key, model_name)
    else:
        model_name = os.getenv("OLLAMA_MODEL", "llama3")
        return query_ollama(prompt, model_name)


# ---------------------------------------------------------------------------
# RAG query
# ---------------------------------------------------------------------------
def query_knowledge_base(query):
    collection = get_db_collection()
    model = get_embedding_model()

    query_embed = model.encode([query]).tolist()

    results = collection.query(
        query_embeddings=query_embed,
        n_results=3,
    )

    context_text = ""
    sources = []

    if results["documents"] and results["documents"][0]:
        for i, doc in enumerate(results["documents"][0]):
            meta = results["metadatas"][0][i]
            context_text += f"\n---\nSource: {meta['source']} (Page {meta['page']})\nContent: {doc}\n"
            sources.append(meta)

    prompt = f"""
    You are a helpful assistant. Answer the user's question based ONLY on the context provided below.
    If the answer is not in the context, say "I couldn't find the answer in the provided documents."

    Context:
    {context_text}

    Question:
    {query}
    """

    try:
        response_text = _generate_with_active_provider(prompt)
    except Exception as e:
        response_text = f"Error generating response: {e}"

    return {
        "response": response_text,
        "source_nodes": sources,
    }


# ---------------------------------------------------------------------------
# Quiz generation
# ---------------------------------------------------------------------------
def generate_quiz(topic, num_questions=5, q_type="MCQ"):
    collection = get_db_collection()
    model = get_embedding_model()

    query_embed = model.encode([topic]).tolist()
    results = collection.query(
        query_embeddings=query_embed,
        n_results=5,
    )

    context_text = ""
    if results["documents"] and results["documents"][0]:
        for doc in results["documents"][0]:
            context_text += f"{doc}\n"

    if not context_text.strip():
        return "No relevant content found in the knowledge base for this topic."

    if q_type == "MCQ":
        prompt = (
            f"Based on the text below, generate {num_questions} Multiple Choice Questions (MCQ) about '{topic}'.\n"
            f"Format:\n1. Question\na) Option\nb) Option\nc) Option\nd) Option\nCorrect Answer: X\nExplanation: ...\n\n"
            f"Text:\n{context_text}"
        )
    else:
        prompt = (
            f"Based on the text below, generate {num_questions} descriptive questions and model answers about '{topic}'.\n"
            f"Format:\nQ1. Question\nAnswer: ...\n\n"
            f"Text:\n{context_text}"
        )

    try:
        return _generate_with_active_provider(prompt)
    except Exception as e:
        return f"Error generating quiz: {e}"