"""Pemuatan data dashboard dari artefak proyek yang sudah tersedia."""
from pathlib import Path
import pandas as pd

BASE_DIR = Path(__file__).resolve().parents[1]

def load_dashboard_data():
    """Baca data clustering dan metrik yang sudah disimpan."""
    data_path = BASE_DIR / "data" / "processed" / "sleep_clusters.parquet"
    metrics_path = BASE_DIR / "data" / "results" / "model_metrics.csv"
    if not data_path.exists():
        raise FileNotFoundError(f"Data hasil clustering tidak ditemukan: {data_path}")
    if not metrics_path.exists():
        raise FileNotFoundError(f"File metrik model tidak ditemukan: {metrics_path}")
    data = pd.read_parquet(data_path)
    metrics = pd.read_csv(metrics_path)
    if data.empty:
        raise ValueError("Data hasil clustering tersedia, tetapi tidak berisi observasi.")
    return data, metrics
