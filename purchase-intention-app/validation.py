"""Strict, shared contract for the UCI session features at inference time."""
from __future__ import annotations

import re
from collections.abc import Mapping

import numpy as np
import pandas as pd

COUNT_FIELDS = {"Administrative", "Informational", "ProductRelated"}
UNIT_INTERVAL_FIELDS = {"BounceRates", "ExitRates", "SpecialDay"}
CODE_FIELDS = {"OperatingSystems", "Browser", "Region", "TrafficType"}
MAX_ROWS = 20_000
MAX_NUMERIC = 1_000_000_000  # operational guard, not a learned range
OUTPUT_FIELDS = {"Probabilitas", "Prediksi", "Persona", "Aksi"}


class InputValidationError(ValueError):
    """User-correctable invalid input, shared by all inference interfaces."""


def _category(value, field):
    if not pd.api.types.is_scalar(value) or pd.isna(value):
        return None
    if field == "Weekend":
        if isinstance(value, (bool, np.bool_)):
            return str(bool(value))
        text = str(value).strip().lower()
        return {"true": "True", "false": "False"}.get(text)
    if isinstance(value, (bool, np.bool_)):
        return None
    text = str(value).strip()
    if field in CODE_FIELDS:
        if not re.fullmatch(r"[0-9]{1,9}(?:\.0+)?", text):
            return None
        return str(int(text.split(".")[0]))
    return text


def validate_frame(data, *, numeric, categorical, options):
    """Return a fresh DataFrame in training order; extra input columns are ignored.

    Error rows are one-based data row positions (not pandas indices or CSV lines).
    This does not impute missing features, silently clip, or retrain a model.
    """
    if isinstance(data, Mapping):
        try:
            df = pd.DataFrame([dict(data)])
        except (ValueError, TypeError, OverflowError) as exc:
            raise InputValidationError("Objek sesi tidak valid atau nilai terlalu besar.") from exc
    elif isinstance(data, pd.DataFrame):
        df = data.copy()
    else:
        raise InputValidationError("Input harus berupa objek sesi atau tabel.")
    if df.columns.duplicated().any():
        raise InputValidationError("Nama kolom duplikat tidak diizinkan.")
    features = [*numeric, *categorical]
    missing = [field for field in features if field not in df.columns]
    if missing:
        raise InputValidationError("Fitur wajib belum lengkap: " + ", ".join(missing))
    if df.empty:
        raise InputValidationError("Tidak ada baris data untuk diprediksi.")
    if len(df) > MAX_ROWS:
        raise InputValidationError(f"Maksimum {MAX_ROWS:,} sesi per permintaan.")
    df = df[features].reset_index(drop=True)
    problems = []

    def record(field, mask, rule):
        positions = np.flatnonzero(np.asarray(mask, dtype=bool)) + 1
        if len(positions):
            sample = ", ".join(map(str, positions[:5]))
            suffix = f" (+{len(positions)-5} lainnya)" if len(positions) > 5 else ""
            problems.append(f"{field}: {rule} (baris data {sample}{suffix})")

    for field in numeric:
        original = df[field]
        unsafe = original.map(lambda v: isinstance(v, (bool, np.bool_)) or not pd.api.types.is_scalar(v))
        try:
            values = pd.to_numeric(original.mask(unsafe), errors="coerce").astype(float)
        except (ValueError, TypeError, OverflowError) as exc:
            raise InputValidationError(f"{field}: nilai numerik tidak dapat diproses.") from exc
        finite = np.isfinite(values)
        record(field, ~finite, "harus angka hingga, tidak kosong")
        record(field, finite & (values < 0), "tidak boleh negatif")
        upper = 1 if field in UNIT_INTERVAL_FIELDS else MAX_NUMERIC
        record(field, finite & (values > upper), f"maksimum {upper}")
        if field in COUNT_FIELDS:
            valid = values.where(finite, 0)
            record(field, finite & (valid != np.floor(valid)), "harus bilangan bulat")
        df[field] = values

    for field in categorical:
        values = df[field].map(lambda v: _category(v, field))
        allowed = set(map(str, options[field]))
        record(field, ~values.isin(allowed), "kategori tidak dikenal; gunakan pilihan model")
        df[field] = values.astype(str)
    if problems:
        raise InputValidationError("; ".join(problems))
    return df


def check_batch_columns(df):
    collisions = sorted(OUTPUT_FIELDS.intersection(df.columns))
    if collisions:
        raise InputValidationError("Hapus kolom hasil prediksi sebelum unggah ulang: " + ", ".join(collisions))
