from langchain_qdrant import QdrantVectorStore
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_classic.chains import RetrievalQA

from config import QDRANT_URL, COLLECTION_NAME


# 1. Embeddings
embeddings = OpenAIEmbeddings()


# 2. Load existing Qdrant collection
vectorstore = QdrantVectorStore.from_existing_collection(
    embedding=embeddings,
    url=QDRANT_URL,
    collection_name=COLLECTION_NAME
)

retriever = vectorstore.as_retriever()


# 3. LLM
llm = ChatOpenAI(model="gpt-4o-mini")


# 4. RAG Chain
qa_chain = RetrievalQA.from_chain_type(
    llm=llm,
    retriever=retriever
)


# 5. Ask question
query = input("Ask: ")
response = qa_chain.invoke(query)

print("\n💡 Answer:")
print(response["result"])