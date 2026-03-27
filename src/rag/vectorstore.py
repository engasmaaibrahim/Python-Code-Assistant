import os, time
from langchain_community.vectorstores import Qdrant
from qdrant_client import QdrantClient
from langchain_community.embeddings import HuggingFaceEmbeddings
from qdrant_client.models import CollectionStatus

def setup_vectorstore(tasks):
    embeddings = HuggingFaceEmbeddings(
        model_name="microsoft/codebert-base",
        encode_kwargs={"normalize_embeddings": True}
    )

    qdrant_api_key = os.getenv("QDRANT_API_KEY")
    if not qdrant_api_key:
        raise ValueError("Missing QDRANT_API_KEY")

    client = QdrantClient(
        url="https://0762546b-450b-4d4c-bc82-0c41230701da.us-west-2-0.aws.cloud.qdrant.io",
        api_key=qdrant_api_key,
        timeout=180.0
    )

    collection_name = "humaneval_tasks"

    collections = client.get_collections().collections
    
    if any(c.name == collection_name for c in collections):
        client.delete_collection(collection_name)
        time.sleep(1)

    vectorstore = Qdrant.from_documents(
        documents=tasks,
        embedding=embeddings,
        collection_name=collection_name,
        url="https://0762546b-450b-4d4c-bc82-0c41230701da.us-west-2-0.aws.cloud.qdrant.io",
        api_key=qdrant_api_key,
        prefer_grpc=False,
    )
    
    batch_size = 10
    for i in range(0, len(tasks), batch_size):
        batch = tasks[i:i + batch_size]
        vectorstore.add_documents(batch)

    return embeddings, vectorstore