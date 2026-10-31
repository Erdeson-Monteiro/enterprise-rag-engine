from fastapi.testclient import TestClient

from app.main import create_app

client = TestClient(create_app())


def test_health() -> None:
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"


def test_ingest_and_hybrid_search() -> None:
    response = client.post(
        "/documents",
        json={
            "documents": [
                {
                    "id": "1",
                    "text": "política de segurança corporativa",
                    "metadata": {"source": "hr"},
                }
            ]
        },
    )
    assert response.status_code == 201
    response = client.post("/search", json={"query": "segurança corporativa", "top_k": 1})
    assert response.status_code == 200
    assert response.json()["results"][0]["id"] == "1"


def test_semantic_cache_hit() -> None:
    client.post(
        "/documents", json={"documents": [{"id": "2", "text": "manual de férias", "metadata": {}}]}
    )
    client.post("/search", json={"query": "manual de férias"})
    response = client.post("/search", json={"query": "manual de férias"})
    assert response.json()["cache_hit"] is True


def test_cache_keeps_results_for_larger_follow_up_request() -> None:
    client.post(
        "/documents",
        json={
            "documents": [
                {"id": "3", "text": "alpha beta", "metadata": {}},
                {"id": "4", "text": "alpha gamma", "metadata": {}},
            ]
        },
    )
    client.post("/search", json={"query": "alpha", "top_k": 1})
    response = client.post("/search", json={"query": "alpha", "top_k": 2})
    assert len(response.json()["results"]) == 2
    assert response.json()["cache_hit"] is True


def test_blank_query_is_rejected() -> None:
    response = client.post("/search", json={"query": "   "})
    assert response.status_code == 422
