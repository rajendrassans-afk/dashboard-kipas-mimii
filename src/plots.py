"""Visualisasi Plotly bertema gelap dengan bahasa sederhana untuk presentasi."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import plotly.graph_objects as go

BG_PLOT = "#0F172A"
GRID_COLOR = "#1E293B"
TEXT_COLOR = "#E2E8F0"
MUTED_COLOR = "#94A3B8"
ACCENT_BLUE = "#38BDF8"
ACCENT_TEAL = "#2DD4BF"
ACCENT_AMBER = "#FBBF24"
ACCENT_RED = "#F87171"
ACCENT_GREEN = "#34D399"


def _base_layout(title: str, height: int = 330, **kwargs: Any) -> dict[str, Any]:
    layout: dict[str, Any] = {
        "title": {"text": title, "font": {"size": 15, "color": TEXT_COLOR}, "x": 0.01},
        "height": height,
        "paper_bgcolor": "rgba(0,0,0,0)",
        "plot_bgcolor": BG_PLOT,
        "font": {"color": TEXT_COLOR, "family": "Inter, Segoe UI, sans-serif", "size": 12},
        "margin": {"l": 52, "r": 20, "t": 44, "b": 44},
        "xaxis": {"gridcolor": GRID_COLOR, "zerolinecolor": GRID_COLOR},
        "yaxis": {"gridcolor": GRID_COLOR, "zerolinecolor": GRID_COLOR},
    }
    layout.update(kwargs)
    return layout


def plot_waveform(y: np.ndarray, sr: int) -> go.Figure:
    step = max(1, len(y) // 4000)
    y_sub = y[::step]
    t = np.arange(len(y_sub)) * (step / float(sr))
    fig = go.Figure(
        go.Scatter(
            x=t,
            y=y_sub,
            mode="lines",
            name="Amplitudo",
            line={"color": ACCENT_BLUE, "width": 1.2},
        )
    )
    fig.update_layout(
        **_base_layout("Bentuk Gelombang Suara (Waveform)", height=320),
        xaxis_title="Waktu (detik)",
        yaxis_title="Amplitudo",
        showlegend=False,
    )
    return fig


def plot_fft_spectrum(freqs: np.ndarray, mag_db: np.ndarray) -> go.Figure:
    step = max(1, len(freqs) // 2500)
    fig = go.Figure(
        go.Scatter(
            x=freqs[::step],
            y=mag_db[::step],
            mode="lines",
            name="Kekuatan Sinyal (dB)",
            line={"color": ACCENT_TEAL, "width": 1.3},
            fill="tozeroy",
            fillcolor="rgba(45, 212, 191, 0.12)",
        )
    )
    fig.update_layout(
        **_base_layout("Spektrum Frekuensi (FFT · Jendela Hann)", height=320),
        xaxis_title="Frekuensi (Hz)",
        yaxis_title="Kekuatan Sinyal (dB)",
        showlegend=False,
    )
    return fig


def plot_spectrogram(
    times: np.ndarray,
    freqs: np.ndarray,
    stft_db: np.ndarray,
    title: str = "Spektrogram STFT (Frekuensi vs Waktu)",
) -> go.Figure:
    z_min = float(np.percentile(stft_db, 5))
    z_max = float(np.percentile(stft_db, 99.5))
    fig = go.Figure(
        go.Heatmap(
            x=times,
            y=freqs,
            z=stft_db,
            colorscale="Magma",
            zmin=z_min,
            zmax=z_max,
            colorbar={"title": "dB", "thickness": 14, "len": 0.85},
        )
    )
    fig.update_layout(
        **_base_layout(title, height=340),
        xaxis_title="Waktu (detik)",
        yaxis_title="Frekuensi (Hz)",
    )
    return fig


def plot_mfcc_heatmap(times: np.ndarray, mfcc: np.ndarray) -> go.Figure:
    coeff_labels = [f"MFCC {i + 1}" for i in range(mfcc.shape[0])]
    fig = go.Figure(
        go.Heatmap(
            x=times,
            y=coeff_labels,
            z=mfcc,
            colorscale="Tealrose",
            colorbar={"title": "Nilai", "thickness": 14, "len": 0.85},
        )
    )
    fig.update_layout(
        **_base_layout("Peta Fitur MFCC terhadap Waktu", height=340),
        xaxis_title="Waktu (detik)",
        yaxis_title="Koefisien MFCC",
    )
    return fig


def plot_mfcc_profile(mfcc_means: np.ndarray) -> go.Figure:
    labels = [f"C{i + 1}" for i in range(len(mfcc_means))]
    colors = [ACCENT_BLUE if v >= 0 else ACCENT_AMBER for v in mfcc_means]
    fig = go.Figure(
        go.Bar(
            x=labels,
            y=mfcc_means,
            marker_color=colors,
            name="Rata-rata MFCC",
        )
    )
    fig.update_layout(
        **_base_layout("Profil Rata-rata 13 Koefisien MFCC", height=310),
        xaxis_title="Koefisien MFCC",
        yaxis_title="Nilai Rata-rata",
        showlegend=False,
    )
    return fig


def plot_probability_gauge(prob: float, t_warn: float = 0.35, t_abn: float = 0.65) -> go.Figure:
    pct = round(float(prob) * 100.0, 1)
    if prob >= t_abn:
        bar_color = ACCENT_RED
    elif prob >= t_warn:
        bar_color = ACCENT_AMBER
    else:
        bar_color = ACCENT_GREEN

    fig = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=pct,
            number={"suffix": "%", "font": {"size": 34, "color": TEXT_COLOR}},
            title={"text": "Skor Kemungkinan Abnormal", "font": {"size": 14, "color": MUTED_COLOR}},
            gauge={
                "axis": {"range": [0, 100], "tickwidth": 1, "tickcolor": MUTED_COLOR},
                "bar": {"color": bar_color, "thickness": 0.28},
                "bgcolor": BG_PLOT,
                "borderwidth": 1,
                "bordercolor": GRID_COLOR,
                "steps": [
                    {"range": [0, t_warn * 100], "color": "rgba(52, 211, 153, 0.16)"},
                    {"range": [t_warn * 100, t_abn * 100], "color": "rgba(251, 191, 36, 0.16)"},
                    {"range": [t_abn * 100, 100], "color": "rgba(248, 113, 113, 0.18)"},
                ],
                "threshold": {
                    "line": {"color": "#FFFFFF", "width": 2},
                    "thickness": 0.75,
                    "value": t_abn * 100,
                },
            },
        )
    )
    fig.update_layout(
        height=230,
        paper_bgcolor="rgba(0,0,0,0)",
        font={"color": TEXT_COLOR},
        margin={"l": 28, "r": 38, "t": 38, "b": 12},
    )
    return fig


def plot_confusion_matrix(cm: list[list[int]]) -> go.Figure:
    z = np.array(cm)
    labels = ["Normal", "Abnormal"]
    text = [[f"{z[r, c]}" for c in range(2)] for r in range(2)]
    fig = go.Figure(
        go.Heatmap(
            z=z,
            x=labels,
            y=labels,
            text=text,
            texttemplate="%{text}",
            textfont={"size": 18, "color": "#FFFFFF"},
            colorscale=[[0.0, "#1E293B"], [1.0, "#0284C7"]],
            showscale=False,
        )
    )
    fig.update_layout(
        **_base_layout(
            "Confusion Matrix (Data Uji)",
            height=340,
            yaxis={"autorange": "reversed", "gridcolor": GRID_COLOR},
        ),
        xaxis_title="Prediksi Model",
        yaxis_title="Kondisi Asli",
    )
    return fig


def plot_roc_curve(fpr: list[float], tpr: list[float], auc_val: float) -> go.Figure:
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=fpr,
            y=tpr,
            mode="lines",
            name=f"Random Forest (AUC = {auc_val:.3f})",
            line={"color": ACCENT_BLUE, "width": 2.5},
            fill="tozeroy",
            fillcolor="rgba(56, 189, 248, 0.14)",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=[0, 1],
            y=[0, 1],
            mode="lines",
            name="Garis Acak (AUC = 0.500)",
            line={"color": MUTED_COLOR, "width": 1.5, "dash": "dash"},
        )
    )
    fig.update_layout(
        **_base_layout("Kurva ROC (Data Uji)", height=340),
        xaxis_title="False Positive Rate (Salah Deteksi)",
        yaxis_title="True Positive Rate (Deteksi Benar)",
        legend={"x": 0.42, "y": 0.08, "bgcolor": "rgba(15, 23, 42, 0.75)"},
    )
    return fig


def plot_feature_importance(imp_records: list[dict[str, Any]], top_n: int = 10) -> go.Figure:
    sub = imp_records[:top_n][::-1]
    fig = go.Figure(
        go.Bar(
            x=[r["importance"] for r in sub],
            y=[r["feature"] for r in sub],
            orientation="h",
            marker_color=ACCENT_TEAL,
            name="Skor Gini",
        )
    )
    fig.update_layout(
        **_base_layout(
            f"{len(sub)} Fitur Paling Berpengaruh (Random Forest)",
            height=340,
            margin={"l": 148, "r": 20, "t": 44, "b": 44},
        ),
        xaxis_title="Tingkat Pengaruh Fitur (Skor Gini)",
        yaxis_title="",
        showlegend=False,
    )
    return fig


def plot_model_comparison(df: pd.DataFrame) -> go.Figure:
    fig = go.Figure()
    metrics = [
        ("accuracy", "Akurasi", ACCENT_BLUE),
        ("f1", "F1-Score", ACCENT_TEAL),
        ("roc_auc", "ROC-AUC", ACCENT_AMBER),
    ]
    for col, label, color in metrics:
        fig.add_trace(
            go.Bar(
                name=label,
                x=df["model"],
                y=df[col],
                marker_color=color,
                text=[f"{v:.2f}" for v in df[col]],
                textposition="outside",
            )
        )
    fig.update_layout(
        **_base_layout(
            "Perbandingan 4 Model (Fitur STFT + MFCC)",
            height=370,
            margin={"l": 52, "r": 20, "t": 68, "b": 44},
            yaxis={"range": [0, 1.14], "gridcolor": GRID_COLOR},
        ),
        barmode="group",
        yaxis_title="Skor",
        legend={"orientation": "h", "y": 1.11, "x": 0.0},
    )
    return fig


def plot_snr_performance(df: pd.DataFrame) -> go.Figure:
    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            name="Akurasi",
            x=df["snr_label"],
            y=df["accuracy"],
            marker_color=ACCENT_BLUE,
            text=[f"{v:.2f}" for v in df["accuracy"]],
            textposition="outside",
        )
    )
    fig.add_trace(
        go.Bar(
            name="ROC-AUC",
            x=df["snr_label"],
            y=df["roc_auc"],
            marker_color=ACCENT_GREEN,
            text=[f"{v:.2f}" for v in df["roc_auc"]],
            textposition="outside",
        )
    )
    fig.update_layout(
        **_base_layout(
            "Pengaruh Tingkat Kebisingan (SNR)",
            height=350,
            margin={"l": 52, "r": 20, "t": 68, "b": 44},
            yaxis={"range": [0, 1.14], "gridcolor": GRID_COLOR},
        ),
        barmode="group",
        xaxis_title="Tingkat Bising (SNR)",
        yaxis_title="Skor",
        legend={"orientation": "h", "y": 1.11, "x": 0.0},
    )
    return fig


def plot_dataset_distribution(meta_df: pd.DataFrame) -> go.Figure:
    grouped = (
        meta_df.groupby(["snr_db", "label"], as_index=False)
        .size()
        .rename(columns={"size": "count"})
    )
    snr_order = [-6, 0, 6]
    snr_labels = [f"{s:+d} dB" if s != 0 else "0 dB" for s in snr_order]

    fig = go.Figure()
    for lbl, name, color in [("normal", "Normal", ACCENT_GREEN), ("abnormal", "Abnormal", ACCENT_RED)]:
        sub = grouped[grouped["label"] == lbl].set_index("snr_db")
        counts = [int(sub.loc[s, "count"]) if s in sub.index else 0 for s in snr_order]
        fig.add_trace(
            go.Bar(
                name=name,
                x=snr_labels,
                y=counts,
                marker_color=color,
                text=counts,
                textposition="auto",
            )
        )
    fig.update_layout(
        **_base_layout(
            "Sebaran Data per Tingkat Bising (SNR)",
            height=330,
            margin={"l": 52, "r": 20, "t": 68, "b": 44},
        ),
        barmode="group",
        xaxis_title="Tingkat Bising (SNR)",
        yaxis_title="Jumlah Audio WAV",
        legend={"orientation": "h", "y": 1.11, "x": 0.0},
    )
    return fig
