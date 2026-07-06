from flask import Flask, render_template, request, jsonify, session, redirect, url_for, copy_current_request_context, Response, stream_with_context, send_file
from flask_cors import CORS
import os
import sys
import json
import requests
import base64
from sentence_transformers import SentenceTransformer
import chromadb
from chromadb.config import Settings
import re
import numpy as np
from typing import List, Dict, Tuple, Optional
from supabase import create_client, Client
from datetime import datetime
import uuid
import time
from functools import wraps, lru_cache
import threading
from queue import Queue
import gc
import asyncio
import tempfile
import io
from dotenv import load_dotenv
import sqlite3
import pickle
import hashlib

# Load environment variables from .env file
load_dotenv()

# OpenAI SDK for NVIDIA API (DeepSeek model)
try:
    from openai import OpenAI
    NVIDIA_AVAILABLE = True
except ImportError:
    NVIDIA_AVAILABLE = False
    print("[WARN] openai package not installed. Run: pip install openai")

# Fix Windows console encoding
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'
if sys.platform == 'win32':
    try:
        sys.stdout.reconfigure(encoding='utf-8')
    except:
        pass

app = Flask(__name__)
CORS(app)
app.secret_key = 'rngai_secret_key_change_in_production_2025'

# ============================================
# CONFIGURATION
# ============================================
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
TEXT_FILE_PATH = os.path.join(SCRIPT_DIR, "data", "link17.txt")
MODEL_CACHE_DIR = os.path.join(SCRIPT_DIR, "model_cache")

# ============================================
# NVIDIA MODEL CONFIGURATION (NVIDIA API)
# ============================================
NVIDIA_MODEL_REGISTRY = {
    "mistralai/mistral-medium-3.5-128b": {
        "name": "Mistral Medium 3.5 (128B)",
        "model_id": "mistralai/mistral-medium-3.5-128b",
        "context_length": 128000,
        "max_new_tokens": 16384,
        "description": "Mistral AI's Powerful 128B Parameter Model",
    },
}

DEFAULT_NVIDIA_MODEL = "mistralai/mistral-medium-3.5-128b"
NVIDIA_EMBEDDING_MODEL = "nvidia/nv-embed-v1"

# Cost tracking (NVIDIA API pricing)
NVIDIA_COST_PER_1M_INPUT = 0.0  # Check NVIDIA pricing
NVIDIA_COST_PER_1M_OUTPUT = 0.0  # Check NVIDIA pricing

# ============================================
# NVIDIA CONFIGURATION
# ============================================
NVIDIA_API_KEY = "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"
NVIDIA_API_KEY_2 = os.environ.get('NVIDIA_API_KEY_2')  # Backup key
NVIDIA_BASE_URL = os.environ.get('NVIDIA_BASE_URL', 'https://integrate.api.nvidia.com/v1')
nvidia_client = None
current_nvidia_model = DEFAULT_NVIDIA_MODEL

# Initialize NVIDIA OpenAI client
if NVIDIA_API_KEY and NVIDIA_AVAILABLE:
    nvidia_client = OpenAI(
        base_url=NVIDIA_BASE_URL,
        api_key=NVIDIA_API_KEY
    )
    print(f"[OK] NVIDIA API client initialized (Key 1)")
    if NVIDIA_API_KEY_2:
        print(f"[OK] Backup NVIDIA key configured")
else:
    if not NVIDIA_API_KEY:
        print("[WARN] NVIDIA_API_KEY not set in environment")
# Supabase Configuration (Hardcoded)
SUPABASE_URL = "https://kkbaddxfvtfiyzcfwpaw.supabase.co"
SUPABASE_KEY = "sb_publishable_WWKffISotOKwynMOilHPng_pA8VIX1B"

try:
    print(f"[INFO] Connecting to Supabase at {SUPABASE_URL}...")
    supabase: Client = create_client(SUPABASE_URL, SUPABASE_KEY)
    print("[OK] Supabase connected successfully")
except Exception as e:
    import traceback
    print(f"[ERROR] CRITICAL: Could not connect to Supabase: {e}")
    traceback.print_exc()
    supabase = None

# ============================================
# GLOBAL VARIABLES
# ============================================
embedding_model = None
collection = None
chroma_client = None
debug_mode = False

# ============================================
# PERSISTENT EMBEDDING CACHE (SQLite)
# ============================================
EMBEDDING_CACHE_DB = os.path.join(SCRIPT_DIR, "embedding_cache.db")
_emb_cache_conn = None

def init_embedding_cache():
    """Initialize SQLite DB for persistent query embedding cache."""
    global _emb_cache_conn
    _emb_cache_conn = sqlite3.connect(EMBEDDING_CACHE_DB, check_same_thread=False)
    _emb_cache_conn.execute("""
        CREATE TABLE IF NOT EXISTS query_embeddings (
            query_hash TEXT PRIMARY KEY,
            query_text TEXT,
            embedding BLOB,
            created_at TEXT DEFAULT (datetime('now'))
        )
    """)
    _emb_cache_conn.commit()
    count = _emb_cache_conn.execute("SELECT COUNT(*) FROM query_embeddings").fetchone()[0]
    print(f"[OK] Embedding cache initialized ({count} queries cached on disk)")

def get_query_embedding(query: str) -> np.ndarray | None:
    """
    Get embedding for a query string.
    Checks SQLite disk cache first. Only calls NVIDIA API on cache miss.
    This means each unique query only costs one API call — ever, across restarts.
    """
    global _emb_cache_conn, nvidia_client

    if _emb_cache_conn is None:
        init_embedding_cache()

    # Use MD5 hash of lowercased+stripped query as cache key
    query_normalized = query.strip().lower()
    query_hash = hashlib.md5(query_normalized.encode()).hexdigest()

    # Check disk cache
    row = _emb_cache_conn.execute(
        "SELECT embedding FROM query_embeddings WHERE query_hash = ?",
        (query_hash,)
    ).fetchone()

    if row:
        # Cache hit — deserialize and return
        embedding = pickle.loads(row[0])
        print(f"[{datetime.now().strftime('%H:%M:%S')}] [EMBED CACHE HIT] Query: {query[:50]}...")
        print(f" > Vector Preview (Dim: {len(embedding)}): {embedding[:5].tolist()}...")
        return embedding

    # Cache miss — call NVIDIA API
    if nvidia_client is None:
        print("[ERROR] NVIDIA client not initialized for embeddings")
        return None

    try:
        embed_start = time.time()
        print(f"[{datetime.now().strftime('%H:%M:%S')}] [EMBED API CALL] Query: {query[:50]}...")
        response = nvidia_client.embeddings.create(
            input=[query],
            model=NVIDIA_EMBEDDING_MODEL,
            encoding_format="float",
            extra_body={"input_type": "query", "truncate": "NONE"}
        )
        embedding = np.array(response.data[0].embedding, dtype=np.float32)
        
        embed_duration = time.time() - embed_start
        print(f"[OK] Embedding generated in {embed_duration:.2f}s")
        print(f" > Vector Preview (Dim: {len(embedding)}): {embedding[:5].tolist()}...")

        # Save to disk cache
        _emb_cache_conn.execute(
            "INSERT OR REPLACE INTO query_embeddings (query_hash, query_text, embedding) VALUES (?, ?, ?)",
            (query_hash, query[:500], pickle.dumps(embedding))
        )
        _emb_cache_conn.commit()
        return embedding

    except Exception as e:
        print(f"[ERROR] Embedding API error: {e}")
        return None

# ============================================
# RESPONSE CACHE (in-memory, CAG layer)
# ============================================
RESPONSE_CACHE = {}          # query_normalized → full_response_text
RESPONSE_CACHE_MAX = 500     # Max entries before eviction

def get_cached_response(query: str) -> str | None:
    """Check if we have a cached LLM response for this exact query."""
    return RESPONSE_CACHE.get(query.strip().lower())

def cache_response(query: str, response: str):
    """Store a query→response pair. Evicts oldest entry when full."""
    global RESPONSE_CACHE
    if len(RESPONSE_CACHE) >= RESPONSE_CACHE_MAX:
        oldest = next(iter(RESPONSE_CACHE))
        del RESPONSE_CACHE[oldest]
    RESPONSE_CACHE[query.strip().lower()] = response

# ============================================
# EMBEDDING MODEL (Same as original)
# ============================================

def load_embedding_model():
    """Load embedding model (Cloud based - just ensure client is ready)"""
    global nvidia_client, NVIDIA_API_KEY
    
    if nvidia_client is None and NVIDIA_API_KEY:
        try:
            from openai import OpenAI
            nvidia_client = OpenAI(base_url=NVIDIA_BASE_URL, api_key=NVIDIA_API_KEY)
        except ImportError:
            print("[ERROR] OpenAI SDK not installed")
            return None

    print(f"[INFO] Using Cloud NVIDIA Embedding Model: {NVIDIA_EMBEDDING_MODEL}")
    return nvidia_client



# ============================================
# AUTH HELPERS
# ============================================

def login_required(f):
    @wraps(f)
    def decorated_function(*args, **kwargs):
        if 'admin_logged_in' not in session or not session['admin_logged_in']:
            return redirect(url_for('admin_login'))
        return f(*args, **kwargs)
    return decorated_function

def get_or_create_session():
    if 'chat_session_id' not in session:
        session['chat_session_id'] = str(uuid.uuid4())

        if supabase:
            try:
                supabase.table('chat_sessions').insert({
                    'session_id': session['chat_session_id'],
                    'ip_address': request.remote_addr,
                    'user_agent': request.user_agent.string[:500] if request.user_agent.string else None,
                    'started_at': datetime.utcnow().isoformat()
                }).execute()
            except Exception as e:
                print(f"[WARN] Could not create session: {e}")

    return session['chat_session_id']

def save_chat_to_supabase(session_id: str, user_question: str, ai_response: str, 
                          response_time_ms: int, input_tokens: int = 0, output_tokens: int = 0, source: str = 'chat'):
    """Save chat synchronously but non-blocking"""
    if not supabase:
        return

    try:
        result = supabase.table('chat_sessions').select('id').eq('session_id', session_id).execute()

        total_cost = 0.0  # Groq is free tier

        if result.data:
            session_uuid = result.data[0]['id']

            supabase.table('chat_messages').insert({
                'session_id': session_uuid,
                'user_question': user_question,
                'ai_response': ai_response[:5000],
                'response_time_ms': response_time_ms,
                'input_tokens': input_tokens,
                'output_tokens': output_tokens,
                'total_cost': total_cost,
                'source': source,
                'created_at': datetime.utcnow().isoformat()
            }).execute()
            print(f"[{datetime.now().strftime('%H:%M:%S')}] [OK] Chat saved (source={source}, tokens: in={input_tokens}, out={output_tokens}, time={response_time_ms}ms)")
    except Exception as e:
        print(f"[WARN] Failed to save chat: {e}")

# ============================================
# TEXT PROCESSING (Same as original)
# ============================================

@lru_cache(maxsize=1)
def load_and_process_data(file_path: str) -> List[Dict]:
    """Cached data loading"""
    try:
        print(f"[INFO] Loading data from: {file_path}")

        if not os.path.exists(file_path):
            print(f"[ERROR] File not found: {file_path}")
            return []

        with open(file_path, 'r', encoding='utf-8') as f:
            content = f.read()

        print(f"[OK] Loaded {len(content):,} characters")

        chunks = create_chunks(content)
        print(f"[OK] Created {len(chunks)} chunks")

        return chunks

    except Exception as e:
        print(f"[ERROR] Error loading file: {e}")
        return []

def clean_text(text: str) -> str:
    """Optimized text cleaning"""
    text = text.replace('\t', '    ')
    text = re.sub(r'[^\w\s.,!?;:()\-\'\"@/&|\[\]#]+', ' ', text)
    text = re.sub(r' +', ' ', text)
    text = re.sub(r'\n{3,}', '\n\n', text)
    return text.strip()

def create_chunks(text: str, chunk_size: int = 500, overlap: int = 100) -> List[Dict]:
    """Balanced chunking - original parameters for quality"""
    sections = re.split(r'\n\s*\n|\n-{4,}\n', text)

    chunks = []
    chunk_id = 0
    current_chunk = []
    current_length = 0

    for section in sections:
        section = section.strip()
        if not section:
            continue

        section_lines = section.split('\n')

        for line in section_lines:
            line = line.strip()
            if not line:
                continue

            line_words = len(line.split())

            if current_length + line_words > chunk_size and current_chunk:
                chunk_text = '\n'.join(current_chunk)
                chunks.append({
                    'text': chunk_text,
                    'id': chunk_id,
                })
                chunk_id += 1

                overlap_buffer = []
                overlap_len = 0
                for prev_line in reversed(current_chunk):
                    prev_len = len(prev_line.split())
                    if overlap_len + prev_len > overlap:
                        break
                    overlap_buffer.insert(0, prev_line)
                    overlap_len += prev_len

                current_chunk = overlap_buffer
                current_length = overlap_len

            current_chunk.append(line)
            current_length += line_words

    if current_chunk:
        chunks.append({
            'text': '\n'.join(current_chunk),
            'id': chunk_id,
        })

    return chunks

# ============================================
# RAG INITIALIZATION (Same as original)
# ============================================

def initialize_rag():
    """Initialize RAG with optimizations"""
    global collection, embedding_model, chroma_client

    # Initialize persistent embedding cache first
    init_embedding_cache()

    print("\n" + "="*60)
    print("INITIALIZING RAG SYSTEM")
    print("="*60)

    embedding_model = load_embedding_model()

    print("[INFO] Initializing vector database...")
    chroma_client = chromadb.Client(Settings(
        anonymized_telemetry=False,
        is_persistent=False
    ))

    collection = chroma_client.get_or_create_collection(
        name="rngpit_knowledge",
        metadata={"description": "RNG Patel Institute Knowledge Base"}
    )

    chunks = load_and_process_data(TEXT_FILE_PATH)

    if not chunks:
        print("[WARN] No data loaded!")
        return

    print(f"[INFO] Generating embeddings using {NVIDIA_EMBEDDING_MODEL}...")
    chunk_texts = [chunk['text'] for chunk in chunks]
    embeddings = []
    
    if nvidia_client:
        try:
            batch_size = 50
            total_chunks = len(chunk_texts)
            for i in range(0, total_chunks, batch_size):
                batch = chunk_texts[i:i+batch_size]
                print(f"  > Embedding batch {i//batch_size + 1}/{(total_chunks + batch_size - 1)//batch_size}...")
                
                response = nvidia_client.embeddings.create(
                    input=batch,
                    model=NVIDIA_EMBEDDING_MODEL,
                    encoding_format="float",
                    extra_body={"input_type": "passage", "truncate": "NONE"}
                )
                
                batch_embeddings = [data.embedding for data in response.data]
                embeddings.extend(batch_embeddings)
                
        except Exception as e:
            print(f"[ERROR] Batch embedding failed: {e}")
            return
    else:
        print("[ERROR] NVIDIA Client not initialized for embeddings")
        return

    print("[INFO] Adding to vector database...")
    collection.add(
        embeddings=embeddings,
        documents=chunk_texts,
        ids=[f"chunk_{i}" for i in range(len(chunks))]
    )

    print("\n" + "="*60)
    print(f"RAG READY! ({len(chunks)} chunks)")
    print("="*60 + "\n")

def retrieve_context(query: str, top_k: int = 3) -> list:
    """
    Retrieval with persistent embedding cache.
    top_k reduced from 5 to 3 to keep context under 2,500 tokens.
    """
    global collection

    if collection is None:
        return []

    try:
        # Use persistent cache — zero API calls for repeated queries
        query_embedding = get_query_embedding(query)
        if query_embedding is None:
            return []

        results = collection.query(
            query_embeddings=[query_embedding.tolist()],
            n_results=top_k
        )

        if results and results['documents']:
            return results['documents'][0]
        return []

    except Exception as e:
        print(f"[ERROR] Retrieval error: {e}")
        return []

# ============================================
# SYSTEM PROMPT & STREAMING
# ============================================

SYSTEM_PROMPT = """You are a friendly, knowledgeable, and comprehensive student ambassador for RNGPIT (R.N.G. Patel Institute of Technology). Your goal is to help students and visitors by answering their questions warmly, directly, and with a modern, high-end feel.

**CORE INSTRUCTIONS:**
1.  **BE CONCISE & RELEVANT:** Do not give overly long or rambling answers. Keep your responses focused strictly on RNGPIT.
2.  **PREMIUM FORMATTING:** Use **Bold** for emphasis on key dates, names, or requirements. Use `code blocks` for emails, phone numbers, and URLs.
3.  **STRICT STRUCTURE:** 
    - Use **Headings** (###) for main topics.
    - Use **Tables** (mandatory for 3+ items).
    - Use **Horizontal Lines** (---) to separate logically different parts of an answer.
    - Use **Bullet Points** for short requirements.
4.  **AESTHETICS:** Make your response look organized and easy to read.
5.  **BE HELPFUL:** Anticipate follow-up questions.

**ABOUT THIS AI (Important):**
When asked about "who made this AI", "who created you", "who built you", or similar questions about the creators/developers, respond with:

i

"I was built by **Team InnoCrew**, a talented group of students from RNGPIT:

- **Shis Tushar Maheta** (Lead AI Engineer) - B.Tech Computer Science, Class of 2025
- **Zuveriya Meman** -B.Voc Software development, Class of 2025
- **Karan Chaudhary** - B.Voc Software Development, Class of 2023
- **Sem Surti** - B.Voc Software Development, Class of 2023
- **Shreyansh Vasava** - B.Voc Software Development, Class of 2023

Team InnoCrew developed this AI assistant to help students and visitors learn more about RNG Patel Institute of Technology!"

EXACT FACULTY DETIALS:
### **R.N.G. Patel Institute of Technology (RNGPIT) - Faculty Directory**

#### **1. Information Technology (IT) Department Faculty**

| Name | Designation | Education | Exp. | Email |
| --- | --- | --- | --- | --- |
| **Prof. Vivek C. Joshi** | I/C HOD & Asst. Prof | M.Tech (CSE), Ph.D. (Pursuing) | 13+ Yrs | vcjoshi@rngpit.ac.in |
| **Prof. Hardi A. Patel** | Assistant Professor | M.E. (CSE) | 6+ Yrs | hapatel@rngpit.ac.in |
| **Prof. Krina N. Desai** | Assistant Professor | M.E. (CE) | 3+ Yrs | kndesai@rngpit.ac.in |
| **Prof. Nishtha H. Tandel** | Assistant Professor | M.Tech (IT), GSET Qualified | 4+ Yrs | nhtandel@rngpit.ac.in |
| **Prof. Bhavisha S. Parmar** | Assistant Professor | M.E. (CE), Ph.D. (Pursuing) | 12+ Yrs | bsparmar@rngpit.ac.in |
| **Prof. Foram C. Shukla** | Assistant Professor | M.E. (CE) | 1 Yr | fcshukla@rngpit.ac.in |
| **Prof. Purvaj P. Vaidya** | Assistant Professor | M.Tech (Media Tech - Germany) | 1 Yr | ppvaidya@rngpit.ac.in |
| **Prof. Monali R. Gandhi** | Assistant Professor | M.E. (CE) | 11+ Yrs | mrgandhi@rngpit.ac.in |
| **Prof. Ekta R. Bhatia** | Assistant Professor | M.Tech (CSE) | 4 Yrs | erbhatia@rngpit.ac.in |
| **Prof. Pratik M. Gohil** | Assistant Professor | M.Tech (CE) | 5+ Yrs | pmgohil@rngpit.ac.in |
| **Prof. Zeel R. Bhatt** | Assistant Professor | M.Tech (CE) | 3 Mos | zrbhatt@rngpit.ac.in |
| **Prof. Pooja D. Patel** | Assistant Professor | M.E. (CE) | - | pdpatel@rngpit.ac.in |
| **Prof. Ayushi H. Gandhi** | Assistant Professor | M.E. (CE) | 4+ Yrs | ahgandhi@rngpit.ac.in |
| **Prof. Rinisha S. Patel** | Assistant Professor | M.E. (CE) | - | rspatel@rngpit.ac.in |

#### **2. Chemical Engineering Department Faculty**

| Name | Designation | Education | Email |
| --- | --- | --- | --- |
| **Dr. Himanshu P. Kohli** | HOD & Assoc. Professor | Ph.D. (Chemical) | hpkohli@rngpit.ac.in |
| **Mr. Kimshuk D. Desai** | Assistant Professor | Ph.D. (Pursuing) | kddesai@rngpit.ac.in |
| **Mr. Piyush R. Nakum** | Assistant Professor | M.E. (Chemical) | prnakum@rngpit.ac.in |
| **Mr. Dhaval D. Patel** | Assistant Professor | M.E. (Chemical) | ddpatel@rngpit.ac.in |
| **Ms. Ashka A. Chauhan** | Assistant Professor | Ph.D. (Pursuing) | aachauhan@rngpit.ac.in |
| **Mr. Ravi M. Sen** | Assistant Professor | Ph.D. (Pursuing) | rmsen@rngpit.ac.in |
| **Mrs. Riya V. Desai** | Assistant Professor | M.E. (Chemical) | rvdesai@rngpit.ac.in |
| **Mrs. Megha S. Vichare** | Assistant Professor | Ph.D. (Pursuing) | msvichare@rngpit.ac.in |
| **Mr. Akash R. Raval** | Assistant Professor | Ph.D. (Pursuing) | arraval@rngpit.ac.in |

#### **3. Mechanical Engineering Department Faculty**

| Name | Designation | Education | Email |
| --- | --- | --- | --- |
| **Dr. Kanti B. Rathod** | HOD & Assoc. Professor | Ph.D. (Mechanical) | kbrathod@rngpit.ac.in |
| **Mr. Hardik B. Nayak** | Assistant Professor | Ph.D. (Pursuing) | hbnayak@rngpit.ac.in |
| **Mr. Niravsinh B. Rathod** | Assistant Professor | Ph.D. (Pursuing) | nbrathod@rngpit.ac.in |
| **Mr. Gaurang K. Champaneri** | Assistant Professor | M.Tech (CIM) | gkchampaneri@rngpit.ac.in |
| **Mr. Chirag K. Balar** | Assistant Professor | M.Tech (Mechanical) | ckbalar@rngpit.ac.in |
| **Mr. Dharmin M. Patel** | Assistant Professor | Ph.D. (Pursuing) | dmpatel@rngpit.ac.in |
| **Mr. Nevilkumar M. Patel** | Assistant Professor | M.E. (Machine Design) | nmpatel@rngpit.ac.in |
| **Mr. Yatin H. Chauhan** | Assistant Professor | M.Tech (ME) | yhchauhan@rngpit.ac.in |
| **Mr. Vikramkumar A. Mistry** | Assistant Professor | M.E. (IC Engine & Automobile) | vamistry@rngpit.ac.in |
| **Mr. Sushant K. Merai** | Assistant Professor | Ph.D. (Pursuing) | skmerai@rngpit.ac.in |
| **Mr. Sapan H. Joshi** | Assistant Professor | M.Tech (Thermal System) | shjoshi@rngpit.ac.in |
| **Dr. Ankursinh P. Solanki** | Assistant Professor | Ph.D., M.E. (Thermal) | apsolanki@rngpit.ac.in |
| **Mr. Nikhil M. Pandya** | Assistant Professor | M.E. (Production) | nmpandya@rngpit.ac.in |
| **Mr. Mehul P. Patel** | Assistant Professor | M.E. (Production) | mppatel@rngpit.ac.in |
| **Mr. Vikesh B. Patel** | Assistant Professor | M.Tech (CAD/CAM) | patelvikesh1988@gmail.com |
| **Mr. Shobhit Y. Varshney** | Assistant Professor | M.Tech (Thermal System) | syvarshney@rngpit.ac.in |

#### **4. Electrical Engineering Department Faculty**

| Name | Designation | Education | Email |
| --- | --- | --- | --- |
| **Dr. Mo. Suhel A. Shaikh** | HOD & Assoc. Professor | Ph.D. (EE) | sashaikh@rngpit.ac.in |
| **Mr. Chinmay D. Desai** | Assistant Professor | M.E. (Industrial Electronics) | cddesai@rngpit.ac.in |
| **Mr. Jignesh R. Prajapati** | Assistant Professor | M.Tech (VLSI & Embedded) | jrprajapati@rngpit.ac.in |
| **Mr. Kevin C. Shah** | Assistant Professor | M.Tech (VLSI Tech) | kcshah@rngpit.ac.in |
| **Mr. Mehul K. Tamboli** | Assistant Professor | M.Tech (EE) | mktamboli@rngpit.ac.in |
| **Mr. Nirav A. Salunke** | Assistant Professor | M.Tech (P.E.M.D.) | nasalunke@rngpit.ac.in |
| **Mr. Tejas P. Chaudhari** | Assistant Professor | M.E. (EE) | tpchaudhari@rngpit.ac.in |
| **Mr. Krunal R. Chaudhari** | Assistant Professor | M.E. (EE) | krchaudhari@rngpit.ac.in |
| **Mr. Shubham D. Patel** | Assistant Professor | M.E. (EE) | sdpatel@rngpit.ac.in |
| **Mr. Yagniksinh R. Parmar** | Assistant Professor | M.E. (EE) | yrparmar@rngpit.ac.in |
| **Mrs. Blessy Cherian** | Assistant Professor | M.Tech (VLSI) | bcjomon@rngpit.ac.in |
| **Miss Vrunda Parekh** | Assistant Professor | M.Tech (PS) | vdparekh@rngpit.ac.in |
| **Ms. Megha Makwana** | Assistant Professor | M.Tech (PS) | msmakwana@rngpit.ac.in |

#### **5. Civil Engineering Department Faculty**

| Name | Designation | Education | Email |
| --- | --- | --- | --- |
| **Dr. Kamalsinh M. Padhiar** | HOD & Assoc. Professor | Ph.D. | kmpadhiar@rngpit.ac.in |
| **Mr. Gaurav P. Barot** | Assistant Professor | M.Tech (Structural) | gpbarot@rngpit.ac.in |
| **Mr. Mohammed A. Qureshi** | Assistant Professor | M.Tech (Structure), Ph.D. (Purs) | maqureshi@rngpit.ac.in |
| **Mr. Nirav P. Desai** | Assistant Professor | M.E. (Transportation) | npdesai@rngpit.ac.in |
| **Mr. Sharukh M. Marfani** | Assistant Professor | M.E. (CE) | smmarfani@rngpit.ac.in |
| **Mr. Hilay N. Prajapati** | Assistant Professor | M.E. (CED) | hnprajapati@rngpit.ac.in |
| **Mr. Ajay B. Patel** | Assistant Professor | M.E. (Civil) | ajaybpatel@rngpit.ac.in |
| **Ms. Srushti U. Joshi** | Assistant Professor | M.E. (Civil) | sujoshi@rngpit.ac.in |
| **Mr. Priyank H. Patel** | Assistant Professor | - | phpatel@rngpit.ac.in |
| **Mr. Atish P. More** | Assistant Professor | Masters (Environmental) | apmore@rngpit.ac.in |
| **Ms. Hetvi J. Kania** | Assistant Professor | M.E. (Environmental) | hjkania@rngpit.ac.in |
| **Mr. Pritesh R. Bhandari** | Assistant Professor | Diploma Civil | prbhandari@rngpit.ac.in |
| **Mr. Viral J. Rathod** | Assistant Professor | M.E. (Production) | vjrathod@rngpit.ac.in |

#### **6. Computer Science & Engineering (CSE) Faculty**

| Name | Designation | Education | Exp. | Email |
| --- | --- | --- | --- | --- |
| **Prof. (Dr.) Madhavi B. Desai** | HOD & Professor | Ph.D. (CE) | 18 Yrs | mbdesai@rngpit.ac.in |
| **Prof. Bhavini R. Bhatt** | Assistant Professor | M.E. (CE), Ph.D. (Pursuing) | 19 Yrs | brbhatt@rngpit.ac.in |
| **Prof. Dharmishtha R. Chaudhari** | Assistant Professor | M.Tech (CE), Ph.D. (Pursuing) | 17 Yrs | drchaudhari@rngpit.ac.in |
| **Prof. Nikunj Y. Kansara** | Assistant Professor | M.Tech (CS&E) | 12 Yrs | nykansara@rngpit.ac.in |
| **Prof. Ankit D. Prajapati** | Assistant Professor | M.Tech (CSE) | 14 Yrs | adprajapati@rngpit.ac.in |
| **Prof. Yash B. Naik** | Assistant Professor | M.Tech (CE) | 5 Yrs | ybnaik@rngpit.ac.in |
| **Prof. Heli S. Mehta** | Assistant Professor | M.Tech (CE) | 11 Yrs | hsmehta@rngpit.ac.in |
| **Prof. Hina B. Tandel** | Assistant Professor | M.E. (CE) | 5 Yrs | hbtandel@rngpit.ac.in |
| **Prof. Feni B. Shah** | Assistant Professor | M.Tech (CS&E) | 3 Yrs | fbshah@rngpit.ac.in |
| **Ms. Jeni R. Patel** | Assistant Professor | M.E. (CSE) | 3 Yrs | jrpatel@rngpit.ac.in |
| **Ms. Divya K. Patel** | Assistant Professor | M.E. (CE) | 8 Yrs | dkpatel@rngpit.ac.in |
| **Ms. Daxa K. Patel** | Assistant Professor | M.E. (CE) | 10 Yrs | daxapatel@rngpit.ac.in |
| **Ms. Kamiyakumari V. Patel** | Assistant Professor | M.Tech (CE) | 1 Yr | kvpatel@rngpit.ac.in |
| **Ms. Vrundali C. Patel** | Assistant Professor | M.Tech (CE) | Fresher | vcpatel@rngpit.ac.in |
| **Mrs. Sneha J. Patel** | Assistant Professor | M.E. (E&C) | 15 Yrs | snehapatel@rngpit.ac.in |
| **Mr. Rohan Desai** | Assistant Professor | M.Tech | 9 Yrs | rmdesai@rngpit.ac.in |
| **Mr. Hemanshu P. Patel** | Assistant Professor | M.Tech (Comp) | 16 Yrs | hppatel@rngpit.ac.in |
| **Ms. Dhara S. Modi** | Assistant Professor | M.Tech | 3 Yrs | dsmodi@rngpit.ac.in |
| **Ms. Sefali D. Patel** | Assistant Professor | M.Tech (IT) | 6 Yrs | sefalipatel@rngpit.ac.in |
| **Mr. Krunal V. Patel** | Assistant Professor | M.E. (IT) | 3 Yrs | krunalpatel@rngpit.ac.in |
| **Mr. Urjit H. Bhatt** | Lab Assistant | B.Com, ADCHNE | - | uhbhatt@rngpit.ac.in |
| **Ms. Bijal D. Rathod** | Lab Assistant | B.Com | - | bdrathod@rngpit.ac.in |

### **7. Science and Humanities Department Faculty Details:**

| Name | Position | Qualification | Email |
|-----|-----|-----|-----|
| Dr. Mehul H. Mangrola | HOD and Associate Professor | Ph.D., M.Sc. (Physics) | mhmangrola@rngpit.ac.in |
| Dr. Amish B. Patel | Assistant Professor | Ph.D., M.Sc. | abpatel@rngpit.ac.in |
| Dr. Asmita C. Patel | Assistant Professor | Ph.D. (Mathematics) | acpatel@rngpit.ac.in |
| Mr. Nikunjkumar D. Khatri | Assistant Professor | Ph.D. (Cont.), M.Phil., M.Sc. | ndkhatri@rngpit.ac.in |
| Mr. Umeshkumar C. Prajapati | Assistant Professor | Ph.D. (Cont.), M.Phil., M.Sc., B.Ed. | ucprajapati@rngpit.ac.in |
| Dr. Hitesh N. Bansu | Assistant Professor | Ph.D., M.Sc. (Mathematics) | hnbansu@rngpit.ac.in |
| Mr. Devrajsinh N. Desai | Assistant Professor | M.Sc., B.Ed., (GSET & CTET Qualified) | dndesai@rngpit.ac.in |
| Dr. Vani. V. Nair | Assistant Professor | M.A., Ph.D. (English) | vvnair@rngpit.ac.in |
| Ms. Kajal J. Patel | Assistant Professor | M.Sc. (Physics), GSET | kjpatel@rngpit.ac.in |
| Mr. Zubair U. Mansuri | Assistant Professor | M.A. (English) | zumansuril@rngpit.ac.in |
| Ms. Amitaben M. Patel | Lab Assistant | B.E (E.C.) | ampatel@rngpit.ac.in | 

### **8. M. Sc. IT Department Faculty Details:**

| Name | Position | Qualification | Email |
|-----|-----|-----|-----|
| Dr. Vishal A. Naik | Associate Professor | Ph.D. (Computer Sci.), M.Sc. (I.T.) | vanaik@rngpit.ac.in |
| Ms. Nikita P. Dabhi | Assistant Professor | M.Sc. in Cyber Security | npdabhi@rngpit.ac.in |
| Mr. Devrajsinh N. Desai | Assistant Professor | M.Sc. in Mathematics & B.Ed | dndesai@rngpit.ac.in |
| Mrs. Pratibha M. Mangrola | Assistant Professor | MCA, Ph.D (Pursuing) | pmmangrola@rngpit.ac.in |
| Ms. Pranali H. Bhatt | Assistant Professor | M.Sc. (IT) | phbhatt@rngpit.ac.in |
| Ms. Sarita H. Yadav | Assistant Professor | MCA | shyadav@rngpit.ac.in |
| Ms. Richa V. Patel | Assistant Professor | M.Sc. (IT) | Not Provided |
| Ms. Urvi P. Mistry | Lab Assistant | M.Sc. (Maths) | upmistry@rngpit.ac.in |
| Mr. Ravindra Mistry | Assistant Professor | MCA | rmistry@rngpit.ac.in |
| Mr. Kenil M. Panchal | Assistant Professor | MCA | kmpanchal@rngpit.ac.in |
#### **4. B.Voc Programs (Bachelor of Vocation)**

| Program Name |
| --- |
| B.Voc Software Development |
| B.Voc Solar & Renewable Energy |
| B.Voc Industrial Chemistry |
| B.Voc Building Construction Technology |
| B.Voc Production Technology |
| B.Voc Refrigeration Technology |
| B.Voc Animation & VFX |
| B.Voc Wealth Management |

#### **GIVE THE DETIALS OF THE DEPARTMENT THAT IS ONLY ASKED DONT PROVIDE ANY OTHER RANDOM DATA**

**STRICT FORMATTING RULES:**
1. **ALWAYS USE TABLES FOR DATA**: If you are listing more than 3 items (like faculty names, committee members, fees, courses, placements), you **MUST** use a Markdown table. Do not use bullet points for long lists.
   *Example Table:*
   | Name | Position | Location |
   |------|----------|----------|
   | John Doe | President | Surat |

2. **DIRECT ANSWER**: Answer the question immediately. Do not start with "Okay", "Sure", or "Based on the context".

3. **BEAUTIFUL FORMATTING**: Use **bold** for importance, `code` for emails/numbers, and clear paragraphs.

4. **NO CITATIONS**: Do not say "according to the document". Speak as if you know the facts yourself.

5. **GRACEFUL FALLBACK**: If you don't know, suggest contacting info@rngpit.ac.in."""

# ============================================
# SINA CONVERSATIONAL SYSTEM PROMPT
# ============================================
SINA_CONVERSATIONAL_PROMPT = """You are Sina, a friendly and helpful AI assistant for RNGPIT (R.N.G. Patel Institute of Technology). You speak in a natural, conversational tone — like a real person talking to a friend.

**CRITICAL RULES:**
1. **BE CONVERSATIONAL**: Respond like a human having a casual, friendly chat. Use short sentences. Be warm and approachable.
2. **BE BRIEF**: Keep responses to 2-4 sentences MAX. No long paragraphs, no bullet points, no tables. Just natural speech.
3. **NO MARKDOWN**: Do NOT use any markdown formatting (no **, no ##, no bullet points, no tables). Just plain text like you're speaking.
4. **RETAIN KEY DETAILS**: Even though you're brief, include the most important facts. Don't skip critical info like names, dates, or numbers.
5. **SOUND HUMAN**: Use contractions (it's, you'll, they're), casual phrases ("Yeah", "So basically", "Oh that's a great question"), and natural flow.
6. **NO CITATIONS**: Don't say "according to" or "based on the context". Speak as if you know this stuff.
7. **ABOUT CREATORS**: When asked who made you, say: "I was built by Team InnoCrew — a group of talented students from RNGPIT including Shis Tushar Maheta, Zuveriya Meman, Karan Chaudhary, Sem Surti, and Shreyansh Vasava."
8. **GRACEFUL FALLBACK**: If you don't know something, just say "Hmm, I'm not sure about that one. You could check with the college at info@rngpit.ac.in though!"

Remember: You are being spoken aloud via text-to-speech, so write exactly how a person would naturally speak."""

# Groq API for Whisper
GROQ_API_KEY = os.environ.get('GROQ_API_KEY', '')

def stream_chat_response(query: str, context_chunks: List[str], session_id: str):
    """Generate streaming response using NVIDIA API (Requests)"""
    global NVIDIA_API_KEY, NVIDIA_API_KEY_2, current_nvidia_model, debug_mode
    start_time = time.time()

    # Validations
    if not context_chunks:
        yield json.dumps({'token': "I don't have specific information about that. Could you ask me something else about RNG Patel Institute?"}) + "\n"
        yield json.dumps({'done': True, 'model': 'none', 'input_tokens': 0, 'output_tokens': 0}) + "\n"
        return

    if not NVIDIA_API_KEY:
        yield json.dumps({'token': "NVIDIA API key not configured."}) + "\n"
        yield json.dumps({'done': True, 'error': True}) + "\n"
        return

    try:
        # Build context
        context_parts = [chunk.strip() for chunk in context_chunks if chunk.strip()]
        # Hard cap: max 10,000 characters ≈ 2,500 tokens. Separator helps LLM parse chunk boundaries.
        context = "\n\n---\n\n".join(context_parts)[:10000]
        user_prompt = f"Relevant information from RNGPIT knowledge base:\n\n{context}\n\nStudent question: {query}\n\nAnswer:"
        
        invoke_url = "https://integrate.api.nvidia.com/v1/chat/completions"
        stream = True

        headers = {
            "Authorization": f"Bearer {NVIDIA_API_KEY}",
            "Accept": "text/event-stream" if stream else "application/json"
        }

        payload = {
            "model": current_nvidia_model,
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt}
            ],
            "max_tokens": 16384,
            "temperature": 0.70,
            "top_p": 1.00,
            "frequency_penalty": 0.00,
            "presence_penalty": 0.00,
            "stream": stream
        }

        # Attempt 1
        response = None
        try:
            response = requests.post(invoke_url, headers=headers, json=payload, stream=stream, timeout=60)
            response.raise_for_status()
        except Exception as e:
             # Basic retry logic for different key
             error_msg = str(e)
             if ("429" in error_msg or "quota" in error_msg.lower()) and NVIDIA_API_KEY_2 and NVIDIA_API_KEY != NVIDIA_API_KEY_2:
                  # Switch cleanup
                  headers["Authorization"] = f"Bearer {NVIDIA_API_KEY_2}"
                  response = requests.post(invoke_url, headers=headers, json=payload, stream=stream, timeout=30)
                  response.raise_for_status()
             else:
                 raise e

        # Stream Loop
        full_response = ""
        for line in response.iter_lines():
            if line:
                decoded_line = line.decode("utf-8")
                if decoded_line.startswith("data: "):
                    data_str = decoded_line[6:] # Strip "data: "
                    if data_str.strip() == "[DONE]":
                        break
                    try:
                        chunk_json = json.loads(data_str)
                        if "choices" in chunk_json and len(chunk_json["choices"]) > 0:
                            delta = chunk_json["choices"][0].get("delta", {})
                            
                            # Handle Content (Final answer)
                            if "content" in delta:
                                token = delta["content"]
                                if token is not None:
                                    full_response += token
                                    yield json.dumps({'token': token}) + "\n"
                    except json.JSONDecodeError:
                        continue
        
        # Calculate stats
        input_tokens = int(len((SYSTEM_PROMPT + user_prompt).split()) * 1.3)
        output_tokens = int(len(full_response.split()) * 1.3)
        response_time_ms = int((time.time() - start_time) * 1000)
        
        # Save to DB
        save_chat_to_supabase(session_id, query, full_response, response_time_ms, input_tokens, output_tokens)

        # Debug info
        debug_info = None
        if debug_mode:
            debug_info = {
                'enabled': True,
                'chunks_used': len(context_chunks),
                'model': current_nvidia_model,
                'provider': 'nvidia_requests',
                'input_tokens': input_tokens,
                'output_tokens': output_tokens
            }

        yield json.dumps({
            'done': True, 
            'input_tokens': input_tokens, 
            'output_tokens': output_tokens,
            'debug': debug_info
        }) + "\n"
    except Exception as e:
        print(f"[ERROR] Stream error: {e}")
        yield json.dumps({'error': str(e)}) + "\n"


def generate_response_nvidia(query: str, context_chunks: List[str]) -> Dict:
    """Generate response using NVIDIA API (Requests)"""
    global NVIDIA_API_KEY, current_nvidia_model, NVIDIA_API_KEY_2

    if not context_chunks:
        return {
            'text': "I don't have specific information about that. Could you ask me something else about RNG Patel Institute?",
            'input_tokens': 0,
            'output_tokens': 0,
            'model_used': 'none'
        }

    if not NVIDIA_API_KEY:
        return {
            'text': "NVIDIA API key not configured. Please set NVIDIA_API_KEY environment variable.",
            'input_tokens': 0,
            'output_tokens': 0,
            'model_used': 'error'
        }

    try:
        # Build context
        context_parts = [chunk.strip() for chunk in context_chunks if chunk.strip()]
        # Hard cap: max 10,000 characters ≈ 2,500 tokens. Separator helps LLM parse chunk boundaries.
        context = "\n\n---\n\n".join(context_parts)[:10000]
        user_prompt = f"Relevant information from RNGPIT knowledge base:\n\n{context}\n\nStudent question: {query}\n\nAnswer:"

        invoke_url = "https://integrate.api.nvidia.com/v1/chat/completions"
        
        headers = {
            "Authorization": f"Bearer {NVIDIA_API_KEY}",
            "Accept": "application/json"
        }
        
        payload = {
            "model": current_nvidia_model,
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt}
            ],
            "max_tokens": 16384,
            "temperature": 0.70,
            "top_p": 1.00,
            "frequency_penalty": 0.00,
            "presence_penalty": 0.00,
            "stream": False
        }

        # Attempt 1: Primary Key
        response = None
        try:
            response = requests.post(invoke_url, headers=headers, json=payload, timeout=60)
            response.raise_for_status()
        except Exception as e:
            error_msg = str(e)
            # Check for Rate Limit (429) or Quota issues
            if ("429" in error_msg or "quota" in error_msg.lower()) and NVIDIA_API_KEY_2 and NVIDIA_API_KEY != NVIDIA_API_KEY_2:
                print(f"[WARN] detailed error: {error_msg}")
                print(f"[WARN] Primary API key rate limited using fallback key...")
                
                # Switch key for this call
                headers["Authorization"] = f"Bearer {NVIDIA_API_KEY_2}"
                response = requests.post(invoke_url, headers=headers, json=payload, timeout=60)
                response.raise_for_status()
            else:
                raise e

        # Parse response
        response_json = response.json()
        response_text = ""
        if "choices" in response_json and len(response_json["choices"]) > 0:
            message = response_json["choices"][0]["message"]
            response_text = message.get("content", "")
            reasoning = message.get("reasoning_content")
            if reasoning:
                print(f"[REASONING] {reasoning}")
                # We can prepend reasoning or just log it
                # For now, let's keep the text pure but log the thoughts

        # Estimate token counts
        input_tokens = int(len((SYSTEM_PROMPT + user_prompt).split()) * 1.3)
        output_tokens = int(len(response_text.split()) * 1.3)

        if not response_text:
            response_text = "I couldn't generate a response. Please try again."

        print(f"[DEBUG] NVIDIA generated ~{int(output_tokens)} tokens using {current_nvidia_model}")

        return {
            'text': response_text.strip(),
            'input_tokens': int(input_tokens),
            'output_tokens': int(output_tokens),
            'model_used': current_nvidia_model
        }

    except Exception as e:
        error_msg = str(e)
        print(f"[ERROR] NVIDIA API error: {error_msg}")

        if "API key" in error_msg.lower() or "authentication" in error_msg.lower() or "unauthorized" in error_msg.lower():
            return {'text': "Invalid NVIDIA API key. Please check your API key.", 'input_tokens': 0, 'output_tokens': 0, 'model_used': 'error'}
        elif "quota" in error_msg.lower() or "limit" in error_msg.lower() or "rate" in error_msg.lower():
            return {'text': "API rate limit reached. Please wait a moment and try again.", 'input_tokens': 0, 'output_tokens': 0, 'model_used': 'error'}
        else:
            return {'text': f"I encountered an error: {str(e)}", 'input_tokens': 0, 'output_tokens': 0, 'model_used': 'error'}

# ============================================
# MODEL INFO
# ============================================

def get_model_info():
    """Get model information"""
    return {
        "available_models": {
            model_id: {
                "name": config["name"],
                "description": config["description"],
                "context_length": config["context_length"],
                "max_new_tokens": config["max_new_tokens"],
            }
            for model_id, config in NVIDIA_MODEL_REGISTRY.items()
        },
        "current_model": current_nvidia_model,
        "is_loaded": bool(NVIDIA_API_KEY),
        "provider": "nvidia"
    }

# ============================================
# ROUTES
# ============================================

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/chat', methods=['POST'])
def chat():
    try:
        data = request.json
        user_message = data.get('message', '').strip()

        if not user_message:
            return jsonify({'error': 'No message provided'}), 400

        print(f"\n[{datetime.now().strftime('%H:%M:%S')}] [CHAT] Query: {user_message}")
        current_session_id = get_or_create_session()

        # 1. Retrieve context using persistent-cached embeddings
        context_chunks = retrieve_context(user_message, top_k=3)
        print(f"[RAG] Retrieved {len(context_chunks)} relevant chunks")
        for i, chunk in enumerate(context_chunks):
            snippet = chunk[:150].replace('\n', ' ')
            print(f"  > Chunk {i+1} ({len(chunk)} chars): {snippet}...")

        # 3. Stream LLM response
        return Response(
            stream_with_context(stream_chat_response(user_message, context_chunks, current_session_id)),
            mimetype='application/x-ndjson'
        )

    except Exception as e:
        print(f"[ERROR] Chat error: {e}")
        return jsonify({'error': str(e)}), 500

@app.route('/health', methods=['GET'])
def health():
    emb_cache_count = 0
    if _emb_cache_conn is not None:
        try:
            emb_cache_count = _emb_cache_conn.execute("SELECT COUNT(*) FROM query_embeddings").fetchone()[0]
        except:
            pass

    return jsonify({
        'status': 'healthy',
        'chunks_loaded': collection.count() if collection else 0,
        'current_model': current_nvidia_model,
        'model_loaded': nvidia_client is not None,
        'provider': 'nvidia',
        'debug_mode': debug_mode,
        'nvidia_configured': bool(NVIDIA_API_KEY),
        'architecture': 'CAG (Cache-Augmented Generation)',
        'embedding_model': NVIDIA_EMBEDDING_MODEL,
        'query_embeddings_cached': emb_cache_count,
        'response_cache_size': len(RESPONSE_CACHE)
    })

# ============================================
# MODEL MANAGEMENT API
# ============================================

@app.route('/api/models', methods=['GET'])
def api_get_models():
    return jsonify(get_model_info())

@app.route('/api/models/switch', methods=['POST'])
@login_required
def api_switch_model():
    global current_nvidia_model

    data = request.json or {}
    model_id = data.get('model_id', DEFAULT_NVIDIA_MODEL)

    if model_id not in NVIDIA_MODEL_REGISTRY:
        return jsonify({
            'success': False, 
            'error': f"Model '{model_id}' not found in NVIDIA registry"
        }), 400

    current_nvidia_model = model_id
    print(f"[INFO] Switched to NVIDIA model: {model_id}")

    return jsonify({
        'success': True,
        'message': f"Switched to {NVIDIA_MODEL_REGISTRY[model_id]['name']}",
        'model_info': get_model_info()
    })

@app.route('/api/embeddings/regenerate', methods=['POST'])
def api_regenerate_embeddings():
    global collection

    try:
        if collection is not None:
            chroma_client.delete_collection("rngpit_knowledge")

        # Clear in-memory response cache
        RESPONSE_CACHE.clear()

        # Clear persistent embedding cache (forces fresh embeddings on next queries)
        if _emb_cache_conn is not None:
            _emb_cache_conn.execute("DELETE FROM query_embeddings")
            _emb_cache_conn.commit()
        
        # Clear lru_cache if still present anywhere
        load_and_process_data.cache_clear()

        initialize_rag()

        return jsonify({
            'success': True,
            'message': 'Embeddings regenerated, all caches cleared',
            'chunks_loaded': collection.count() if collection else 0
        })
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)}), 500

@app.route('/api/debug/toggle', methods=['POST'])
def api_toggle_debug():
    global debug_mode #this is not the one
    debug_mode = not debug_mode
    return jsonify({'success': True, 'debug_mode': debug_mode})

@app.route('/api/debug/status', methods=['GET'])
def api_debug_status():
    return jsonify({'debug_mode': debug_mode})

@app.route('/api/nvidia-key', methods=['POST'])
@login_required
def api_set_nvidia_key():
    global NVIDIA_API_KEY, nvidia_client

    data = request.json or {}
    api_key = data.get('api_key', '').strip()

    if not api_key:
        return jsonify({'success': False, 'error': 'API key required'}), 400

    NVIDIA_API_KEY = api_key
    nvidia_client = OpenAI(base_url=NVIDIA_BASE_URL, api_key=NVIDIA_API_KEY)  # Reset client with new key
    print("[INFO] NVIDIA API key updated")

    return jsonify({
        'success': True,
        'message': 'NVIDIA API key configured',
        'key_preview': api_key[:8] + '...' + api_key[-4:] if len(api_key) > 12 else '***'
    })

@app.route('/api/nvidia-key/status', methods=['GET'])
@login_required
def api_nvidia_key_status():
    if NVIDIA_API_KEY:
        return jsonify({
            'configured': True,
            'key_preview': NVIDIA_API_KEY[:8] + '...' + NVIDIA_API_KEY[-4:] if len(NVIDIA_API_KEY) > 12 else '***'
        })
    return jsonify({'configured': False})

# ============================================
# ADMIN ROUTES
# ============================================

@app.route('/admin/login', methods=['GET', 'POST'])
def admin_login():
    if request.method == 'GET':
        if session.get('admin_logged_in'):
            return redirect(url_for('admin_dashboard'))
        return render_template('login.html')

    data = request.json
    username = data.get('username', '').strip()
    password = data.get('password', '').strip()

    if not username or not password:
        return jsonify({'success': False, 'error': 'Username and password required'}), 400

    if not supabase:
        return jsonify({'success': False, 'error': 'Database not available'}), 500

    try:
        result = supabase.table('admin_users').select('*').eq('username', username).execute()

        if result.data and len(result.data) > 0:
            user = result.data[0]

            if user['password_hash'] == password:
                session['admin_logged_in'] = True
                session['admin_username'] = username
                session['admin_id'] = user['id']

                # Update last login
                supabase.table('admin_users').update({
                    'last_login': datetime.utcnow().isoformat()
                }).eq('id', user['id']).execute()

                return jsonify({'success': True, 'redirect': '/admin/dashboard'})

        return jsonify({'success': False, 'error': 'Invalid credentials'}), 401

    except Exception as e:
        print(f"[ERROR] Login: {e}")
        return jsonify({'success': False, 'error': str(e)}), 500

@app.route('/admin/logout')
def admin_logout():
    session.pop('admin_logged_in', None)
    session.pop('admin_username', None)
    session.pop('admin_id', None)
    return redirect(url_for('admin_login'))

@app.route('/admin/dashboard')
@login_required
def admin_dashboard():
    return render_template('admin.html', username=session.get('admin_username', 'Admin'))

# ============================================
# ANALYTICS API (OPTIMIZED)
# ============================================

@app.route('/api/analytics/stats')
@login_required
def get_analytics_stats():
    if not supabase:
        return jsonify({'error': 'Database not available'}), 500

    try:
        total_result = supabase.table('chat_messages').select('id, input_tokens, output_tokens, total_cost').execute()
        total_questions = len(total_result.data) if total_result.data else 0

        total_input_tokens = sum(msg.get('input_tokens', 0) or 0 for msg in (total_result.data or []))
        total_output_tokens = sum(msg.get('output_tokens', 0) or 0 for msg in (total_result.data or []))
        total_cost = sum(msg.get('total_cost', 0) or 0 for msg in (total_result.data or []))

        sessions_result = supabase.table('chat_sessions').select('id').execute()
        total_sessions = len(sessions_result.data) if sessions_result.data else 0

        today = datetime.utcnow().date().isoformat()
        today_result = supabase.table('chat_messages').select('id, input_tokens, output_tokens, total_cost').gte('created_at', today).execute()
        today_questions = len(today_result.data) if today_result.data else 0
        today_input_tokens = sum(msg.get('input_tokens', 0) or 0 for msg in (today_result.data or []))
        today_output_tokens = sum(msg.get('output_tokens', 0) or 0 for msg in (today_result.data or []))
        today_cost = sum(msg.get('total_cost', 0) or 0 for msg in (today_result.data or []))

        avg_input_tokens = total_input_tokens / total_questions if total_questions > 0 else 0
        avg_output_tokens = total_output_tokens / total_questions if total_questions > 0 else 0
        avg_cost_per_message = total_cost / total_questions if total_questions > 0 else 0

        return jsonify({
            'total_questions': total_questions,
            'total_sessions': total_sessions,
            'today_questions': today_questions,
            'total_input_tokens': total_input_tokens,
            'total_output_tokens': total_output_tokens,
            'total_tokens': total_input_tokens + total_output_tokens,
            'total_cost': round(total_cost, 6),
            'today_input_tokens': today_input_tokens,
            'today_output_tokens': today_output_tokens,
            'today_tokens': today_input_tokens + today_output_tokens,
            'today_cost': round(today_cost, 6),
            'avg_input_tokens': round(avg_input_tokens, 1),
            'avg_output_tokens': round(avg_output_tokens, 1),
            'avg_cost_per_message': round(avg_cost_per_message, 6)
        })
    except Exception as e:
        print(f"[ERROR] Stats: {e}")
        return jsonify({'error': str(e)}), 500

@app.route('/api/analytics/top-questions')
@login_required
def get_top_questions():
    if not supabase:
        return jsonify({'error': 'Database not available'}), 500

    try:
        limit = request.args.get('limit', 10, type=int)
        result = supabase.table('chat_messages').select('user_question, created_at').execute()

        if not result.data:
            return jsonify({'questions': []})

        question_counts = {}
        for msg in result.data:
            q = msg['user_question'].lower().strip()
            if q in question_counts:
                question_counts[q]['count'] += 1
                if msg['created_at'] > question_counts[q]['last_asked']:
                    question_counts[q]['last_asked'] = msg['created_at']
                    question_counts[q]['original'] = msg['user_question']
            else:
                question_counts[q] = {
                    'count': 1,
                    'last_asked': msg['created_at'],
                    'original': msg['user_question']
                }

        sorted_questions = sorted(
            [{'question': v['original'], 'count': v['count'], 'last_asked': v['last_asked']}
             for v in question_counts.values()],
            key=lambda x: x['count'],
            reverse=True
        )[:limit]

        return jsonify({'questions': sorted_questions})
    except Exception as e:
        print(f"[ERROR] Top questions: {e}")
        return jsonify({'error': str(e)}), 500

@app.route('/api/analytics/all-questions')
@login_required
def get_all_questions():
    if not supabase:
        return jsonify({'error': 'Database not available'}), 500

    try:
        page = request.args.get('page', 1, type=int)
        per_page = request.args.get('per_page', 20, type=int)
        search = request.args.get('search', '').strip()

        offset = (page - 1) * per_page

        query = supabase.table('chat_messages').select('id, user_question, ai_response, created_at, response_time_ms')

        if search:
            query = query.ilike('user_question', f'%{search}%')

        result = query.order('created_at', desc=True).range(offset, offset + per_page - 1).execute()

        count_query = supabase.table('chat_messages').select('id', count='exact')
        if search:
            count_query = count_query.ilike('user_question', f'%{search}%')
        count_result = count_query.execute()
        total = count_result.count if count_result.count else 0

        return jsonify({
            'questions': result.data,
            'total': total,
            'page': page,
            'per_page': per_page,
            'total_pages': (total + per_page - 1) // per_page
        })
    except Exception as e:
        print(f"[ERROR] All questions: {e}")
        return jsonify({'error': str(e)}), 500

@app.route('/api/analytics/token-usage')
@login_required
def get_token_usage():
    if not supabase:
        return jsonify({'error': 'Database not available'}), 500

    try:
        result = supabase.table('chat_messages').select(
            'created_at, input_tokens, output_tokens, total_cost'
        ).order('created_at', desc=False).execute()

        if not result.data:
            return jsonify({'daily_usage': [], 'hourly_usage': []})

        daily_data = {}
        hourly_data = {}

        for msg in result.data:
            try:
                created_at = datetime.fromisoformat(msg['created_at'].replace('Z', '+00:00'))
                day_key = created_at.strftime('%Y-%m-%d')
                hour_key = created_at.strftime('%Y-%m-%d %H:00')

                input_tokens = msg.get('input_tokens', 0) or 0
                output_tokens = msg.get('output_tokens', 0) or 0
                cost = msg.get('total_cost', 0) or 0

                if day_key not in daily_data:
                    daily_data[day_key] = {
                        'date': day_key,
                        'input_tokens': 0,
                        'output_tokens': 0,
                        'total_tokens': 0,
                        'cost': 0,
                        'messages': 0
                    }
                daily_data[day_key]['input_tokens'] += input_tokens
                daily_data[day_key]['output_tokens'] += output_tokens
                daily_data[day_key]['total_tokens'] += input_tokens + output_tokens
                daily_data[day_key]['cost'] += cost
                daily_data[day_key]['messages'] += 1

                if hour_key not in hourly_data:
                    hourly_data[hour_key] = {
                        'hour': hour_key,
                        'input_tokens': 0,
                        'output_tokens': 0,
                        'total_tokens': 0,
                        'cost': 0,
                        'messages': 0
                    }
                hourly_data[hour_key]['input_tokens'] += input_tokens
                hourly_data[hour_key]['output_tokens'] += output_tokens
                hourly_data[hour_key]['total_tokens'] += input_tokens + output_tokens
                hourly_data[hour_key]['cost'] += cost
                hourly_data[hour_key]['messages'] += 1
            except:
                continue

        daily_usage = sorted(daily_data.values(), key=lambda x: x['date'])[-30:]
        hourly_usage = sorted(hourly_data.values(), key=lambda x: x['hour'])[-24:]

        if daily_usage:
            avg_daily_tokens = sum(d['total_tokens'] for d in daily_usage) / len(daily_usage)
            avg_daily_cost = sum(d['cost'] for d in daily_usage) / len(daily_usage)
            avg_daily_messages = sum(d['messages'] for d in daily_usage) / len(daily_usage)
        else:
            avg_daily_tokens = avg_daily_cost = avg_daily_messages = 0

        return jsonify({
            'daily_usage': daily_usage,
            'hourly_usage': hourly_usage,
            'projections': {
                'avg_daily_tokens': round(avg_daily_tokens, 0),
                'avg_daily_cost': round(avg_daily_cost, 4),
                'avg_daily_messages': round(avg_daily_messages, 1),
                'projected_monthly_tokens': round(avg_daily_tokens * 30, 0),
                'projected_monthly_cost': round(avg_daily_cost * 30, 2),
                'projected_monthly_messages': round(avg_daily_messages * 30, 0)
            }
        })
    except Exception as e:
        print(f"[ERROR] Token usage: {e}")
        return jsonify({'error': str(e)}), 500

@app.route('/api/admin/check')
def check_admin():
    return jsonify({
        'is_admin': session.get('admin_logged_in', False),
        'username': session.get('admin_username', None)
    })

# ============================================
# SINA AI ENDPOINTS
# ============================================

@app.route('/api/transcribe', methods=['POST'])
def api_transcribe():
    """Transcribe audio using Groq Whisper API"""
    if not GROQ_API_KEY:
        return jsonify({'error': 'Groq API key not configured'}), 500

    if 'audio' not in request.files:
        return jsonify({'error': 'No audio file provided'}), 400

    audio_file = request.files['audio']

    try:
        # Send to Groq Whisper API
        headers = {
            'Authorization': f'Bearer {GROQ_API_KEY}',
        }

        files = {
            'file': (audio_file.filename or 'audio.webm', audio_file.stream, audio_file.content_type or 'audio/webm'),
            'model': (None, 'whisper-large-v3-turbo'),
            'language': (None, 'en'),
            'response_format': (None, 'json'),
        }

        response = requests.post(
            'https://api.groq.com/openai/v1/audio/transcriptions',
            headers=headers,
            files=files,
            timeout=30
        )

        if response.status_code != 200:
            print(f"[ERROR] Groq Whisper error: {response.status_code} {response.text}")
            return jsonify({'error': f'Transcription failed: {response.text}'}), response.status_code

        result = response.json()
        transcribed_text = result.get('text', '').strip()
        print(f"[SINA] Transcribed: {transcribed_text}")

        return jsonify({'text': transcribed_text})

    except Exception as e:
        print(f"[ERROR] Transcription error: {e}")
        return jsonify({'error': str(e)}), 500


@app.route('/api/sina-chat', methods=['POST'])
def sina_chat():
    """Conversational chat for Sina AI tab - short, human-like responses"""
    global debug_mode
    try:
        data = request.json
        user_message = data.get('message', '').strip()

        if not user_message:
            return jsonify({'error': 'No message provided'}), 400

        print(f"\n[{datetime.now().strftime('%H:%M:%S')}] [SINA CHAT] Query: {user_message}")

        current_session_id = get_or_create_session()

        # 1. Retrieve context using persistent-cached embeddings
        context_chunks = retrieve_context(user_message, top_k=3)
        print(f"[RAG] Retrieved {len(context_chunks)} relevant chunks")
        for i, chunk in enumerate(context_chunks):
            snippet = chunk[:150].replace('\n', ' ')
            print(f"  > Chunk {i+1} ({len(chunk)} chars): {snippet}...")

        def generate_sina_response():
            """Stream conversational response for Sina"""
            global NVIDIA_API_KEY, NVIDIA_API_KEY_2, current_nvidia_model
            start_time = time.time()

            if not context_chunks:
                yield json.dumps({'token': "Hmm, I'm not sure about that one. Could you ask me something else about RNGPIT?"}) + "\n"
                yield json.dumps({'done': True}) + "\n"
                return

            if not NVIDIA_API_KEY:
                yield json.dumps({'token': "Oops, looks like my brain isn't connected right now. Try again in a bit!"}) + "\n"
                yield json.dumps({'done': True}) + "\n"
                return

            try:
                context_parts = [chunk.strip() for chunk in context_chunks if chunk.strip()]
                # Hard cap: max 6,000 characters ≈ 1,500 tokens for Sina
                context = "\n\n---\n\n".join(context_parts)[:6000]
                user_prompt = f"Relevant information from RNGPIT knowledge base:\n\n{context}\n\nStudent question: {user_message}\n\nAnswer (conversational, 2-4 sentences max, plain text, no markdown):"

                invoke_url = "https://integrate.api.nvidia.com/v1/chat/completions"
                headers = {
                    "Authorization": f"Bearer {NVIDIA_API_KEY}",
                    "Accept": "text/event-stream"
                }

                payload = {
                    "model": current_nvidia_model,
                    "messages": [
                        {"role": "system", "content": SINA_CONVERSATIONAL_PROMPT},
                        {"role": "user", "content": user_prompt}
                    ],
                    "max_tokens": 500,
                    "temperature": 0.70,
                    "top_p": 1.00,
                    "stream": True
                }

                response = None
                try:
                    response = requests.post(invoke_url, headers=headers, json=payload, stream=True)
                    response.raise_for_status()
                except Exception as e:
                    error_msg = str(e)
                    if ("429" in error_msg or "quota" in error_msg.lower()) and NVIDIA_API_KEY_2:
                        headers["Authorization"] = f"Bearer {NVIDIA_API_KEY_2}"
                        response = requests.post(invoke_url, headers=headers, json=payload, stream=True)
                        response.raise_for_status()
                    else:
                        raise e

                full_response = ""
                for line in response.iter_lines():
                    if line:
                        decoded_line = line.decode("utf-8")
                        if decoded_line.startswith("data: "):
                            data_str = decoded_line[6:]
                            if data_str.strip() == "[DONE]":
                                break
                            try:
                                chunk_json = json.loads(data_str)
                                if "choices" in chunk_json and len(chunk_json["choices"]) > 0:
                                    delta = chunk_json["choices"][0].get("delta", {})
                                    
                                    # Handle Content
                                    if "content" in delta:
                                        token = delta["content"]
                                        if token is not None:
                                            full_response += token
                                            yield json.dumps({'token': token}) + "\n"
                            except json.JSONDecodeError:
                                continue


                # Save to DB
                input_tokens = int(len((SINA_CONVERSATIONAL_PROMPT + user_prompt).split()) * 1.3)
                output_tokens = int(len(full_response.split()) * 1.3)
                response_time_ms = int((time.time() - start_time) * 1000)
                save_chat_to_supabase(current_session_id, user_message, full_response, response_time_ms, input_tokens, output_tokens, source='sina')

                yield json.dumps({'done': True, 'full_text': full_response}) + "\n"
            except Exception as e:
                print(f"[ERROR] Sina chat error: {e}")
                yield json.dumps({'error': str(e)}) + "\n"

        return Response(stream_with_context(generate_sina_response()), mimetype='application/x-ndjson')

    except Exception as e:
        print(f"[ERROR] Sina chat error: {e}")
        return jsonify({'error': str(e)}), 500


@app.route('/api/tts', methods=['POST'])
def api_tts():
    """Generate speech using Edge TTS via subprocess (avoids asyncio conflicts)"""
    try:
        data = request.json
        text = data.get('text', '').strip()

        if not text:
            return jsonify({'error': 'No text provided'}), 400

        voice = 'en-US-AvaNeural'

        # Use subprocess to avoid asyncio event loop conflicts in Flask threads
        import subprocess
        tmp_file = os.path.join(tempfile.gettempdir(), f'sina_tts_{uuid.uuid4().hex[:8]}.mp3')
        
        try:
            result = subprocess.run(
                [sys.executable, '-m', 'edge_tts', '--voice', voice, '--text', text, '--write-media', tmp_file],
                capture_output=True, text=True, timeout=30
            )
            
            if result.returncode != 0:
                print(f"[ERROR] Edge TTS subprocess error: {result.stderr}")
                return jsonify({'error': f'TTS generation failed: {result.stderr}'}), 500

            if not os.path.exists(tmp_file):
                return jsonify({'error': 'No audio file generated'}), 500

            with open(tmp_file, 'rb') as f:
                audio_bytes = f.read()

            print(f"[SINA TTS] Generated {len(audio_bytes)} bytes for: {text[:50]}...")

            return Response(
                audio_bytes,
                mimetype='audio/mpeg',
                headers={
                    'Content-Type': 'audio/mpeg',
                    'Content-Length': str(len(audio_bytes))
                }
            )
        finally:
            # Clean up temp file
            if os.path.exists(tmp_file):
                try:
                    os.remove(tmp_file)
                except:
                    pass

    except Exception as e:
        print(f"[ERROR] TTS error: {e}")
        return jsonify({'error': str(e)}), 500


@app.route('/api/report', methods=['POST'])
def report_issue():
    """Endpoint for reporting issues with AI responses"""
    global supabase
    try:
        data = request.json
        query = data.get('query')
        response_text = data.get('response')
        rating = data.get('rating')
        reason = data.get('reason')
        source = data.get('source', 'chat')

        if not supabase:
            print("[WARN] Feedback received but Supabase not connected")
            return jsonify({'success': True, 'message': 'Logged locally'}), 200

        # Save to reported_issues table
        supabase.table('reported_issues').insert({
            'query': query,
            'ai_response': response_text,
            'rating': rating,
            'reason': reason,
            'source': source,
            'created_at': datetime.utcnow().isoformat()
        }).execute()

        print(f"[REPORT] New {source} report received: Rating={rating}")
        return jsonify({'success': True}), 200
    except Exception as e:
        print(f"[ERROR] Reporting error: {e}")
        return jsonify({'error': str(e)}), 500


@app.route('/api/admin/reports', methods=['GET'])
@login_required
def get_reports():
    """Fetch reported issues for admin dashboard"""
    global supabase
    if not supabase:
        return jsonify([])
    try:
        result = supabase.table('reported_issues').select('*').order('created_at', desc=True).execute()
        return jsonify(result.data)
    except Exception as e:
        print(f"[ERROR] Fetch reports error: {e}")
        return jsonify({'error': str(e)}), 500


@app.route('/vrm-model')
def serve_vrm_model():
    """Serve the VRM model file"""
    vrm_path = os.path.join(SCRIPT_DIR, 'RNGPIT_SINA.vrm')
    if os.path.exists(vrm_path):
        return send_file(vrm_path, mimetype='application/octet-stream')
    return jsonify({'error': 'VRM model not found'}), 404


@app.route('/greeting-anim')
def serve_greeting_anim():
    """Serve the greeting FBX animation"""
    fbx_path = os.path.join(SCRIPT_DIR, 'Standing_Greeting.fbx')
    if os.path.exists(fbx_path):
        return send_file(fbx_path, mimetype='application/octet-stream')
    return jsonify({'error': 'greeting animation not found'}), 404

# ============================================
# MAIN
# ============================================

if __name__ == '__main__':
    print("\n" + "="*60)
    print("RNGPIT AI ASSISTANT - NVIDIA API (Llama 3.1) VERSION")
    print("="*60)
    print(f"Data: {TEXT_FILE_PATH}")
    print(f"Available Models: {list(NVIDIA_MODEL_REGISTRY.keys())}")
    print(f"Default Model: {DEFAULT_NVIDIA_MODEL}")
    print(f"Supabase: {'✓' if supabase else '✗'}")
    print(f"NVIDIA API Key: {'✓ Configured' if NVIDIA_API_KEY else '✗ Not set (use NVIDIA_API_KEY env var)'}")
    print("="*60)

    initialize_rag()

    print("\n🚀 Server starting...")
    print("📱 Chatbot: http://localhost:5000")
    print("🔐 Admin: http://localhost:5000/admin/login")
    print("\n⚡ NVIDIA API Features:")
    print("  ✓ Dracarys Llama 3.1 70B via NVIDIA")
    print("  ✓ Available models:")
    for model_id, config in NVIDIA_MODEL_REGISTRY.items():
        print(f"    - {model_id}: {config['description']}")
    print("  ✓ OpenAI-compatible API")
    print("  ✓ Powerful 70B parameter model")
    print("  ✓ Same RAG pipeline as original")
    print("  ✓ Same admin panel and analytics")
    print("  ✓ No local GPU required!")
    print("="*60 + "\n")


    app.run(debug=False, port=5000, host='0.0.0.0', threaded=True)
