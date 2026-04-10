from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings
from langchain_qdrant import QdrantVectorStore
from qdrant_client import QdrantClient

from config import QDRANT_URL, COLLECTION_NAME


# 1. Load PDF
loader = PyPDFLoader("data/Report.pdf")
documents = loader.load()


# 2. Chunking
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=50
)
chunks = text_splitter.split_documents(documents)


# 3. Embeddings
embeddings = OpenAIEmbeddings()


# 4. Connect Qdrant
client = QdrantClient(url=QDRANT_URL)


# 5. Store in Qdrant (AUTO CREATES COLLECTION ✅)
vectorstore = QdrantVectorStore.from_documents(
    documents=chunks,
    embedding=embeddings,
    url=QDRANT_URL,
    collection_name=COLLECTION_NAME
)


print("✅ Ingestion complete!")