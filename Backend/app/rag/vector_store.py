from langchain_qdrant import QdrantVectorStore
from qdrant_client import QdrantClient


from app.rag.embedding import get_embedding_model

COLLECTION_NAME = "enterprise_documents"

def get_qdrant_client():
    return QdrantClient(
        url="http://localhost:6333"
    )


def get_vector_store():
    embeddings = get_embedding_model()
    client = get_qdrant_client()
    return QdrantVectorStore(
        client= client,
        collection_name= COLLECTION_NAME,
        embeddings= embeddings
    )

