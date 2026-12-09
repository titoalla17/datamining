from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from core import EXAMPLES, FEATURES, DEFAULT_EXAMPLE

APP = Path(__file__).resolve().parents[1]


def test_model_contract(engine):
    assert engine.threshold == pytest.approx(0.354)
    assert len(engine.personas) == 5
    assert engine.rf.named_steps["model"].n_estimators == 700
    assert engine.kmeans.n_clusters == 5
    assert engine.rf.classes_.tolist() == [0, 1]


@pytest.mark.parametrize("example", EXAMPLES.values())
def test_inference_explanation_and_persona(engine, example):
    result = engine.analyze(example)
    p = result["probability"]
    assert np.isfinite(p) and 0 <= p <= 1
    assert result["label"] == int(p >= engine.threshold)
    assert result["persona"]["name"] in [v["name"] for v in engine.personas.values()]
    assert result["action"]
    assert result["base_rate"] + result["explanation"]["contribution"].sum() == pytest.approx(p, abs=1e-7)
    assert set(result["explanation"]["feature"]) == set(FEATURES)


def test_batch_matches_single(engine):
    data = pd.DataFrame(list(EXAMPLES.values()))
    result = engine.batch(data)
    assert len(result) == len(data)
    for i, example in enumerate(EXAMPLES.values()):
        single = engine.analyze(example)
        assert result.iloc[i]["Probabilitas"] == pytest.approx(single["probability"], abs=1e-10)
        assert result.iloc[i]["Persona"] == single["persona"]["name"]
        assert result.iloc[i]["Prediksi"] == ("Membeli" if single["label"] else "Tidak membeli")


def test_saved_test_predictions(engine):
    # Reference CSV contains scores rounded to 5 decimals, not a new model evaluation.
    reference = pd.read_csv(APP / "model/test_predictions.csv")
    sample = reference.sample(n=min(40, len(reference)), random_state=42)
    frame = engine.frame(sample)
    np.testing.assert_allclose(engine.proba(frame), sample["Probabilitas"], atol=5.1e-6, rtol=0)
    names = [engine.personas[int(i)]["name"] for i in engine.persona_id(frame)]
    assert names == sample["Persona"].tolist()


def test_threshold_boundary(engine):
    assert engine.band(engine.threshold) == "high"
    assert engine.band(np.nextafter(engine.threshold, 0)) == "mid"
    assert engine.band(np.nextafter(0.15, 0)) == "low"


def test_working_directory_independent(engine, monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    from core import Engine
    fresh = Engine()
    assert fresh.analyze(EXAMPLES[DEFAULT_EXAMPLE])["probability"] == pytest.approx(
        engine.analyze(EXAMPLES[DEFAULT_EXAMPLE])["probability"])
