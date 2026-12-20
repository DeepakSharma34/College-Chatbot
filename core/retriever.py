import time
import httpx
from config.database import get_qdrant_client, COLLECTION_NAME
from fastembed import TextEmbedding, SparseTextEmbedding

from qdrant_client.http.exceptions import ResponseHandlingException
from qdrant_client.models import Prefetch, Filter, FieldCondition, MatchValue, FusionQuery, Fusion


def _is_transient_connection_error(exc: Exception) -> bool:
    """Checks whether an error is a transient TCP/HTTP reset such as Errno 104."""
    if isinstance(exc, (ConnectionResetError, BrokenPipeError, httpx.TransportError, ResponseHandlingException)):
        return True
    if isinstance(exc, OSError) and getattr(exc, "errno", None) in (104, 110, 32):
        return True
    msg = str(exc).lower()
    return any(
        token in msg
        for token in (
            "connection reset by peer",
            "errno 104",
            "server disconnected",
            "broken pipe",
            "remote protocol error",
        )
    )


class CollegeKnowledgeRetriever:
    def __init__(self):
        """ Initializes the database client and embedding engines for searching. """
        self.client = get_qdrant_client()
        self.dense_model = TextEmbedding(model_name="BAAI/bge-small-en-v1.5")
        self.sparse_model = SparseTextEmbedding(model_name="prithivida/Splade_PP_en_v1")

    def _reconnect_client(self):
        """Closes stale Qdrant client sockets and creates a fresh connection."""
        try:
            self.client.close()
        except Exception:
            pass
        self.client = get_qdrant_client()

    def _query_with_retry(self, dense_vector, sparse_vector, query_filter, top_k: int, max_attempts: int = 3):
        """Runs hybrid Qdrant search with automatic reconnect and backoff on transient resets."""
        last_error = None
        for attempt in range(1, max_attempts + 1):
            try:
                return self.client.query_points(
                    collection_name=COLLECTION_NAME,
                    prefetch=[
                        Prefetch(query=dense_vector, using="dense", limit=top_k * 2),
                        Prefetch(query=sparse_vector, using="sparse", limit=top_k * 2)
                    ],
                    query=FusionQuery(fusion=Fusion.RRF),
                    query_filter=query_filter,
                    limit=top_k
                )
            except Exception as exc:
                last_error = exc
                if attempt < max_attempts and _is_transient_connection_error(exc):
                    print(f"Qdrant connection reset (attempt {attempt}/{max_attempts}): {exc}. Reconnecting...")
                    time.sleep(attempt)
                    self._reconnect_client()
                    continue
                raise
        raise last_error

    def search_knowledge_base(self, user_query: str, target_category: str = None, top_k: int = 3) -> list:
        """
        Converts query to vectors, performs a hybrid search in Qdrant, and applies metadata filtering.
        """
        # Generate search vectors for the user's question
        dense_vector = list(self.dense_model.embed([user_query]))[0].tolist()
        
        sparse_vector_raw = list(self.sparse_model.embed([user_query]))[0]
        sparse_vector = {
            "indices": sparse_vector_raw.indices.tolist(),
            "values": sparse_vector_raw.values.tolist()
        }

        # Setup metadata filter if a specific category is requested
        query_filter = None
        if target_category and target_category not in ("All", "General"):
            query_filter = Filter(
                must=[FieldCondition(key="category", match=MatchValue(value=target_category))]
            )

        results = self._query_with_retry(dense_vector, sparse_vector, query_filter, top_k)

        # Fallback to unfiltered search if the category filter returned no matches
        if not results.points and query_filter is not None:
            results = self._query_with_retry(dense_vector, sparse_vector, None, top_k)

        retrieved_contexts = [point.payload["text"] for point in results.points if point.payload]
        return retrieved_contexts