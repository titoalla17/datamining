import pytest

from core import DEFAULT_EXAMPLE, EXAMPLES, FEATURES

BASE = EXAMPLES[DEFAULT_EXAMPLE]


@pytest.fixture(scope="module")
def client():
    from flask_app.app import app
    app.config.update(TESTING=True)
    return app.test_client()


def test_health_and_personas(client):
    assert client.get("/api/health").get_json()["status"] == "ok"
    assert len(client.get("/api/personas").get_json()) == 5
    assert client.get("/").status_code == 200


def test_prediction_parity(client, engine):
    response = client.post("/api/predict", json=BASE)
    assert response.status_code == 200
    out = response.get_json()
    result = engine.analyze(BASE)
    assert out["probability_purchase"] == pytest.approx(result["probability"], abs=1e-12)
    assert out["prediction"] == result["label"]
    assert out["persona"]["name"] == result["persona"]["name"]


@pytest.mark.parametrize("body", [{}, {"PageValues": 1}, {**BASE, "Month": "Jan"},
                                  {**BASE, "PageValues": -5}, {**BASE, "extra": 1},
                                  {**BASE, "ExitRates": None}, [], {**BASE, "ProductRelated": True}])
def test_invalid_api(client, body):
    res = client.post("/api/predict", json=body)
    assert res.status_code == 400
    assert res.get_json()["error"]


def test_malformed_json(client):
    res = client.post("/api/predict", data="{", content_type="application/json")
    assert res.status_code == 400


def test_example_defaults_explicit(client):
    res = client.post("/api/predict?example_defaults=1", json={"PageValues": 12.5})
    assert res.status_code == 200
    assert set(res.get_json()["defaulted_fields"]) == set(FEATURES) - {"PageValues"}


def test_form(client):
    assert client.post("/predict", data=BASE).status_code == 200
    assert client.post("/predict", data={**BASE, "PageValues": -1}).status_code == 400
