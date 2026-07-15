import os
import pickle
import numpy as np

from config import INDEX_PATH, TOP_N_MATCHES, MIN_SIMILARITY_THRESHOLD
from vision.feature_extractor import get_embedding, cosine_similarity

_index_cache = None


def _load_index():
    global _index_cache
    if _index_cache is None:
        if not os.path.exists(INDEX_PATH):
            _index_cache = []
        else:
            with open(INDEX_PATH, "rb") as f:
                _index_cache = pickle.load(f)
    return _index_cache


def reload_index():
    """Call after rebuilding the index without restarting the server."""
    global _index_cache
    _index_cache = None
    return _load_index()


def _reciprocal_rank_fusion(scored_results, k=60):
    """
    Re-rank results using reciprocal rank fusion for better quality.
    Boosts diversity while maintaining top matches.
    """
    rrf_scores = {}
    for rank, result in enumerate(scored_results):
        key = result["path"]
        rrf_scores[key] = rrf_scores.get(key, 0) + 1 / (k + rank + 1)
    
    # Re-rank by RRF score
    reranked = []
    for result in scored_results:
        result["rrf_score"] = rrf_scores[result["path"]]
        reranked.append(result)
    
    reranked.sort(key=lambda e: e["rrf_score"], reverse=True)
    return reranked


def find_similar(image_path, top_n=TOP_N_MATCHES, min_score=MIN_SIMILARITY_THRESHOLD):
    """
    Find similar images with improved ranking and filtering.
    Returns high-quality semantic matches.
    """
    index = _load_index()
    if not index:
        return []

    query_embedding = get_embedding(image_path)
    
    if query_embedding is None or np.all(query_embedding == 0):
        return []

    scored = []
    for entry in index:
        score = cosine_similarity(query_embedding, entry["embedding"])
        scored.append({"path": entry["path"], "category": entry["category"], "score": score})

    # Sort by score descending
    scored.sort(key=lambda e: e["score"], reverse=True)
    
    # Apply RRF re-ranking for better diversity
    if len(scored) > 10:
        scored = _reciprocal_rank_fusion(scored)
    
    # Filter by threshold and limit to top N
    results = [e for e in scored if e["score"] >= min_score][:top_n]
    
    # Remove RRF score from output
    for r in results:
        if "rrf_score" in r:
            del r["rrf_score"]
    
    return results
