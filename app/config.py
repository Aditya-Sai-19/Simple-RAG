import os
from dotenv import load_dotenv

load_dotenv()

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")

QDRANT_URL = "http://localhost:6333"
COLLECTION_NAME = "pdf_rag"