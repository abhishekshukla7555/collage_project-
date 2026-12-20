"""Saari settings ek jagah. Secret keys sirf .env file se aati hain."""
import os
from pathlib import Path

from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env")

# --- OpenRouter ---
OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY", "")
OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"
MODEL = os.getenv("OPENROUTER_MODEL", "meta-llama/llama-3.3-70b-instruct:free")

# --- App ---
COLLEGE_NAME = os.getenv("COLLEGE_NAME", "Sample Institute of Technology")
DB_PATH = os.getenv("DB_PATH", str(BASE_DIR / "campusmind.db"))
DATA_DIR = BASE_DIR / "data"

# --- LLM / agent limits ---
MAX_TOOL_ROUNDS = 4        # ek sawal pe model max itni baar tools call kar sakta hai
HISTORY_MESSAGES = 20      # model ko last itne messages bhejte hain
RAG_TOP_K = 4              # RAG mein kitne chunks uthane hain
RAG_MIN_SCORE = 0.05       # isse kam similarity wale chunks ignore

# --- Personal documents (My Document mode) ---
DOC_FULL_CONTEXT_CHARS = 12000   # isse chhota document poora model ko bhejte hain (summary ke liye best)
DOC_TOP_K = 8                    # bade document me kitne chunks bhejne hain
MAX_UPLOAD_MB = 10               # ek file ki max size
MAX_PERSONAL_DOCS = 10           # ek user ke max personal documents
