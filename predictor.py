"""
predictor.py - Simulator profil harian berbasis model K-Prototypes.

Dipakai oleh halaman "Model Comparison & Simulator" pada dashboard Dash.
Logika di sini sama dengan fungsi make_inputs / kp_distances / closeness pada
notebook kprototypes_sleep_health_segmentation.ipynb (sudah diuji: hasilnya
cocok 100% dengan kolom `cluster` pada kprototypes_cluster_results.csv).

Contoh pemakaian:
    from predictor import predict_profile
    hasil = predict_profile(
        sleep_duration_hrs=6, sleep_quality_score=6, rem_percentage=20,
        deep_sleep_percentage=20, stress_score=7, cognitive_performance_score=55,
        work_hours_that_day=8, exercise_day=0, felt_rested=0)
    hasil["cluster"], hasil["profil"], hasil["kedekatan"]
"""
from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

MODEL_PATH = Path(os.environ.get(
    "KPROTO_MODEL_PATH",
    Path(__file__).resolve().parent / "models" / "kprototypes_model.joblib",
))

# Metadata form input: label, satuan, rentang pada data latih (min/max), nilai awal, langkah.
# Rentang diambil dari sleep_health_dataset.csv (100.000 baris); default = median.
FEATURE_META = {
    "sleep_duration_hrs":          {"label": "Durasi tidur",             "unit": "jam",   "min": 3.0, "max": 10.5,  "default": 6.4,  "step": 0.1},
    "sleep_quality_score":         {"label": "Kualitas tidur",           "unit": "1-10",  "min": 1.0, "max": 10.0,  "default": 4.9,  "step": 0.1},
    "rem_percentage":              {"label": "Persentase tidur REM",     "unit": "%",     "min": 10.0, "max": 30.0, "default": 20.3, "step": 0.1},
    "deep_sleep_percentage":       {"label": "Persentase tidur dalam",   "unit": "%",     "min": 5.0, "max": 30.0,  "default": 20.3, "step": 0.1},
    "stress_score":                {"label": "Tingkat stres",            "unit": "1-10",  "min": 1.0, "max": 10.0,  "default": 5.8,  "step": 0.1},
    "cognitive_performance_score": {"label": "Skor performa kognitif",   "unit": "0-100", "min": 0.0, "max": 100.0, "default": 60.0, "step": 1.0},
    "work_hours_that_day":         {"label": "Jam kerja hari itu",       "unit": "jam",   "min": 0.0, "max": 18.0,  "default": 7.4,  "step": 0.1},
    "exercise_day":                {"label": "Olahraga hari itu",        "unit": "0/1",   "options": {0: "Tidak", 1: "Ya"},   "default": 0},
    "felt_rested":                 {"label": "Merasa segar saat bangun", "unit": "0/1",   "options": {0: "Tidak", 1: "Ya"},   "default": 0},
}


@lru_cache(maxsize=1)
def load_bundle() -> dict:
    """Muat model sekali saja (di-cache)."""
    return joblib.load(MODEL_PATH)


def required_features() -> list[str]:
    """Ambil urutan fitur yang diperlukan model."""
    b = load_bundle()
    return list(b["core_num"]) + list(b["core_cat"])


def profile_names() -> dict[int, str]:
    """Ambil nama profil dari model tersimpan."""
    return dict(load_bundle()["profile_names"])


def _validate(vals: dict) -> tuple[pd.DataFrame, list[str]]:
    """Cek kelengkapan & tipe input. Mengembalikan DataFrame 1 baris + daftar peringatan."""
    b = load_bundle()
    num, cat = list(b["core_num"]), list(b["core_cat"])

    missing = [f for f in num + cat if f not in vals or vals[f] is None]
    if missing:
        raise ValueError(f"Fitur belum diisi: {missing}")

    row = {}
    warnings: list[str] = []
    for f in num:
        try:
            row[f] = float(vals[f])
        except (TypeError, ValueError):
            raise ValueError(f"Nilai '{f}' harus berupa angka, diterima: {vals[f]!r}")
        if not np.isfinite(row[f]):
            raise ValueError(f"Nilai '{f}' harus berupa angka berhingga.")
        meta = FEATURE_META.get(f)
        if meta and not (meta["min"] <= row[f] <= meta["max"]):
            warnings.append(
                f"{meta['label']} = {row[f]:g} berada di luar rentang data latih "
                f"({meta['min']:g}-{meta['max']:g}); hasil kurang andal."
            )
    for f in cat:
        if vals[f] not in (0, 1):
            raise ValueError(f"Nilai '{f}' harus 0 atau 1, diterima: {vals[f]!r}")
        row[f] = int(vals[f])

    return pd.DataFrame([row])[num + cat], warnings


def _distances(df: pd.DataFrame) -> np.ndarray:
    """Jarak K-Prototypes ke setiap centroid: jarak numerik (terstandardisasi) + gamma * ketidakcocokan kategorik."""
    b = load_bundle()
    m = b["model"]
    Xn = m["scaler"].transform(df[b["core_num"]])
    Xc = df[b["core_cat"]].to_numpy(dtype=int)
    d_num = ((Xn[:, None, :] - m["cn"][None, :, :]) ** 2).sum(axis=2)
    d_cat = (Xc[:, None, :] != m["cc"][None, :, :]).sum(axis=2)
    return d_num + m["gamma"] * d_cat


def _closeness(D: np.ndarray) -> np.ndarray:
    """Indeks kedekatan relatif (BUKAN probabilitas): jumlah seluruh cluster = 1."""
    inv = 1.0 / np.maximum(D, 1e-9)
    return inv / inv.sum(axis=1, keepdims=True)


def predict_profile(**vals) -> dict:
    """
    Prediksi cluster untuk satu individu.

    Return:
        cluster     : int, cluster terdekat
        profil      : str, nama profil cluster tsb
        kedekatan   : {cluster: indeks kedekatan}   (jumlah = 1, bukan probabilitas)
        jarak       : {cluster: jarak ke centroid}
        ambiguity   : kedekatan tertinggi ke-2 / tertinggi ke-1 (mendekati 1 = batas dua cluster, kurang tegas)
        peringatan  : list[str], input di luar rentang data latih
    """
    df, warnings = _validate(vals)
    D = _distances(df)[0]
    u = _closeness(D[None, :])[0]
    order = np.argsort(-u)
    names = profile_names()
    k = int(D.argmin())
    return {
        "cluster": k,
        "profil": names[k],
        "kedekatan": {int(c): float(u[c]) for c in range(len(u))},
        "jarak": {int(c): float(D[c]) for c in range(len(D))},
        "ambiguity": float(u[order[1]] / u[order[0]]),
        "peringatan": warnings,
    }


def cluster_centroids() -> pd.DataFrame:
    """Karakteristik tiap cluster (satuan asli) untuk tombol 'Lihat Karakteristik Cluster'."""
    b = load_bundle()
    m = b["model"]
    cent = pd.DataFrame(m["scaler"].inverse_transform(m["cn"]), columns=b["core_num"])
    for j, f in enumerate(b["core_cat"]):
        cent[f] = m["cc"][:, j].astype(int)
    cent.insert(0, "profil", [b["profile_names"][i] for i in range(len(cent))])
    cent.index.name = "cluster"
    return cent.round(2)


if __name__ == "__main__":
    contoh = dict(sleep_duration_hrs=8.0, sleep_quality_score=7, rem_percentage=22,
                  deep_sleep_percentage=22, stress_score=3, cognitive_performance_score=80,
                  work_hours_that_day=4, exercise_day=1, felt_rested=1)
    print(predict_profile(**contoh))
    print(cluster_centroids().T)
