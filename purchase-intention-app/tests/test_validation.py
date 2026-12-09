import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from core import CATEGORICAL, EXAMPLES, FEATURES, NUMERIC, DEFAULT_EXAMPLE
from validation import InputValidationError, check_batch_columns, validate_frame

OPTIONS = json.loads((Path(__file__).resolve().parents[1] / "model/model_info.json").read_text())["category_options"]
BASE = EXAMPLES[DEFAULT_EXAMPLE]


def validate(data):
    return validate_frame(data, numeric=NUMERIC, categorical=CATEGORICAL, options=OPTIONS)


@pytest.mark.parametrize("example", EXAMPLES.values())
def test_examples(example):
    result = validate(example)
    assert list(result.columns) == FEATURES
    assert len(result) == 1
    assert all(result[c].dtype.kind == "f" for c in NUMERIC)


@pytest.mark.parametrize("field,value", [
    ("ProductRelated", 0.5), ("Administrative", -1), ("ProductRelated_Duration", -1),
    ("ExitRates", 1.01), ("BounceRates", -0.01), ("SpecialDay", 2),
    ("PageValues", np.inf), ("PageValues", np.nan), ("PageValues", "not a number"),
    ("PageValues", None), ("PageValues", True), ("PageValues", [1]),
    ("Month", "Jan"), ("Month", None), ("Browser", "999"), ("Browser", True),
    ("Weekend", "maybe"), ("Weekend", None), ("VisitorType", {}),
])
def test_invalid_values(field, value):
    with pytest.raises(InputValidationError, match=field):
        validate({**BASE, field: value})


def test_normalization_and_no_mutation():
    raw = {**BASE, "Browser": 2.0, "Weekend": "FALSE", "TrafficType": 2}
    out = validate(raw)
    assert out.loc[0, "Browser"] == "2"
    assert out.loc[0, "Weekend"] == "False"
    assert out.loc[0, "TrafficType"] == "2"
    assert raw["Browser"] == 2.0


def test_missing_empty_and_row_position():
    with pytest.raises(InputValidationError, match="PageValues"):
        validate({k: v for k, v in BASE.items() if k != "PageValues"})
    with pytest.raises(InputValidationError, match="Tidak ada baris"):
        validate(pd.DataFrame(columns=FEATURES))
    raw = pd.DataFrame([BASE, {**BASE, "PageValues": -5}], index=[100, 200])
    with pytest.raises(InputValidationError, match="baris data 2"):
        validate(raw)


def test_duplicate_and_reserved_columns():
    raw = pd.DataFrame([BASE])
    with pytest.raises(InputValidationError, match="duplikat"):
        validate(pd.concat([raw, raw[["PageValues"]]], axis=1))
    with pytest.raises(InputValidationError, match="Probabilitas"):
        check_batch_columns(raw.assign(Probabilitas=0.5))
