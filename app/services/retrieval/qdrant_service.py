import logfire
from qdrant_client import QdrantClient
from qdrant_client.http import models
from app.config import get_settings
from app.ingestion.embedding.embed_chunks import embed_query


client = QdrantClient(
    url=get_settings().qdrant_url,
    api_key=get_settings().qdrant_api_key.get_secret_value()
)

def search_enterprise_knowledge(query: str, limit: int = 8):
    """
    Performs a high-precision search in the enterprise knowledge base.
    Uses the modern query_points interface.
    """
    try:
        query_vector = embed_query(query)
        response = client.query_points(
            collection_name=get_settings().qdrant_collection,
            query=query_vector,
            limit=limit,
            with_payload=True # JSON
        )
        results = []
        for res in response.points:
            results.append({
                "content": res.payload.get("text", ""),
                "source": res.payload.get("source", "Unknown"),
                "score": res.score
            })
        return results
    except Exception as e:
        logfire.error(f"❌ Qdrant Search Failed: {e}")
        return []