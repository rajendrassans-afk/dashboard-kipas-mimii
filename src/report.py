"""Laporan ringkas hasil pengujian sampel — NRP 2 / Soal 45."""

from __future__ import annotations

from datetime import datetime

import pandas as pd


def build_sample_report(history_df: pd.DataFrame | None = None) -> str:
    """Bangun laporan Markdown yang fokus pada hasil pengujian sampel sesuai spreadsheet."""
    df = history_df if history_df is not None else pd.DataFrame()
    total = len(df)
    n_normal = int((df["Kondisi"] == "NORMAL").sum()) if total and "Kondisi" in df.columns else 0
    n_waspada = int((df["Kondisi"] == "WASPADA").sum()) if total and "Kondisi" in df.columns else 0
    n_abnormal = int((df["Kondisi"] == "ABNORMAL").sum()) if total and "Kondisi" in df.columns else 0

    lines = [
        "# Laporan Pengujian Kondisi Kipas Pendingin Panel Elektronika",
        "",
        "## 1. Identitas Proyek",
        "- **Nama**: Muhammad Rajendra Nesha Atmaja",
        "- **NRP**: 2125600002 (No. Urut Spreadsheet: 2)",
        "- **Kelas**: 2 D4 ELKA A — D4 Teknik Elektronika",
        "- **Mata Kuliah**: Matematika 3 (Soal 45)",
        "- **Judul Proyek**: Klasifikasi Kondisi Kipas Pendingin Panel Elektronika",
        "- **Metode**: STFT + MFCC + Random Forest",
        f"- **Tanggal Laporan**: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        "",
        "## 2. Ringkasan Hasil Uji Sampel",
        f"- **Total Sampel Diuji**: {total} audio",
        f"- **Normal**: {n_normal} · **Waspada**: {n_waspada} · **Abnormal**: {n_abnormal}",
        "",
        "## 3. Tabel Hasil Pengujian Sampel",
    ]

    if total > 0:
        lines.append("| Waktu | Nama File | Sumber | Durasi (s) | Skor Anomali | Kondisi | Peringatan |")
        lines.append("|---|---|---|---:|---:|---|---|")
        for _, row in df.iterrows():
            lines.append(
                f"| {row['Waktu']} | {row['Nama File']} | {row['Sumber']} | "
                f"{row['Durasi (s)']} | {row['Skor Anomali']} | {row['Kondisi']} | {row['Peringatan']} |"
            )
    else:
        lines.append("_Belum ada sampel yang diuji pada sesi ini._")

    lines.extend(
        [
            "",
            "## 4. Catatan Validitas",
            "- Hasil klasifikasi ini berupa **prototipe indikatif** untuk pemantauan awal kondisi kipas panel elektronika, **bukan sertifikasi alat**.",
            "- Status **Waspada / Abnormal** didasarkan pada pola suara dan **tidak otomatis mengidentifikasi jenis kerusakan fisik tertentu** tanpa pengecekan langsung.",
            "",
        ]
    )
    return "\n".join(lines)
