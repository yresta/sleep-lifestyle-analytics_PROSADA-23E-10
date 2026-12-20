# Sleep & Lifestyle Analytics Dashboard

Dashboard analitik pola tidur, gaya hidup, segmentasi cluster, dan simulator profil berbasis Python Dash.

## Status implementasi

- Empat halaman utama: Overview & Data Explorer, Sleep & Lifestyle Explorer, Cluster Profile Explorer, dan Model Comparison & Simulator.
- Dashboard membaca data hasil clustering dari `data/processed/sleep_clusters.parquet` dan metrik dari `data/results/model_metrics.csv`.
- Simulator memakai artefak model K-Prototypes tersimpan di `models/kprototypes_model.joblib`; tidak melakukan training ulang saat tombol prediksi ditekan.
- Dataset mentah, hasil clustering per algoritma, notebook asli, dan gambar referensi disertakan.
- Model HDBSCAN memerlukan dependensi `hdbscan` yang sesuai untuk proses pemuatan model. Dashboard memakai hasil clustering tersimpan, bukan memuat ulang model HDBSCAN.

## Struktur folder

```text
sleep-lifestyle-analytics/
├── app.py
├── predictor.py
├── requirements.txt
├── README.md
├── .gitignore
├── assets/
│   ├── style.css
│   ├── logo.png
│   └── favicon.ico
├── services/
│   ├── __init__.py
│   └── data_loader.py
├── data/
│   ├── raw/sleep_health_dataset.csv
│   ├── processed/sleep_clusters.parquet
│   └── results/
│       ├── model_metrics.csv
│       └── hasil clustering CSV per algoritma
├── models/
│   └── model tersimpan
├── notebooks/
│   └── notebook asli untuk GMM, K-Prototypes, FCM, dan HDBSCAN
└── data/profile_names.json
```

## Menjalankan di Windows / VS Code

Buka folder proyek ini di VS Code, lalu jalankan perintah berikut di terminal PowerShell:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
python app.py
```

Gunakan Python 3.11 atau versi yang kompatibel dengan seluruh dependency model. Jika PowerShell memblokir aktivasi environment, jalankan terminal Command Prompt dan gunakan:

```bat
.venv\Scripts\activate.bat
```

Kemudian buka alamat lokal yang dicetak oleh Dash di terminal (umumnya `http://127.0.0.1:8050`).

## Fitur halaman

1. **Overview & Data Explorer** — KPI data, distribusi cluster dan variabel, serta sampel data yang mengikuti filter cluster dan gender.
2. **Sleep & Lifestyle Explorer** — scatter plot dengan pemilihan variabel, distribusi per cluster, heatmap korelasi, dan ringkasan korelasi deskriptif.
3. **Cluster Profile Explorer** — memilih algoritma dan cluster untuk membandingkan ukuran serta karakteristik numerik berdasarkan label hasil clustering yang tersimpan.
4. **Model Comparison & Simulator** — tabel metrik evaluasi dan simulator profil K-Prototypes. Indeks kedekatan pada simulator adalah ukuran relatif jarak, bukan probabilitas.