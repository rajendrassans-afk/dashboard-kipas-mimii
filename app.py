"""Dashboard Klasifikasi Kondisi Kipas Pendingin Panel Elektronika — NRP 2 / Soal 45.

Muhammad Rajendra Nesha Atmaja · 2125600002 · 2 D4 ELKA A · Matematika 3
Metode: STFT + MFCC + Random Forest
"""

from __future__ import annotations

import json
import time
from datetime import datetime
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from src.dsp import TARGET_SR, compute_fft_spectrum, compute_stft, extract_feature_vector, load_and_validate_wav
from src.plots import (
    plot_confusion_matrix,
    plot_dataset_distribution,
    plot_feature_importance,
    plot_fft_spectrum,
    plot_mfcc_heatmap,
    plot_mfcc_profile,
    plot_model_comparison,
    plot_probability_gauge,
    plot_roc_curve,
    plot_snr_performance,
    plot_spectrogram,
    plot_waveform,
)
from src.report import build_sample_report

ROOT = Path(__file__).resolve().parent
ARTIFACTS_DIR = ROOT / "artifacts"
DATA_DIR = ROOT / "data"

st.set_page_config(
    page_title="Klasifikasi Kondisi Kipas · NRP 2",
    page_icon="🌀",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .block-container {
        padding-top: 1.4rem;
        padding-bottom: 2rem;
        max-width: 1360px;
    }
    .id-card {
        background: linear-gradient(135deg, #111827 0%, #1E293B 100%);
        border: 1px solid #334155;
        border-radius: 12px;
        padding: 0.9rem 1rem;
        margin-bottom: 0.8rem;
    }
    .id-card h3 {
        margin: 0 0 0.25rem 0;
        font-size: 1.05rem;
        color: #38BDF8;
    }
    .id-card p {
        margin: 0.1rem 0;
        font-size: 0.82rem;
        color: #CBD5E1;
        line-height: 1.35;
    }
    .status-card {
        border-radius: 12px;
        padding: 1.15rem 1.25rem;
        border: 1px solid;
        min-height: 215px;
        display: flex;
        flex-direction: column;
        justify-content: space-between;
    }
    .status-normal {
        background: rgba(16, 185, 129, 0.10);
        border-color: rgba(52, 211, 153, 0.45);
    }
    .status-waspada {
        background: rgba(245, 158, 11, 0.10);
        border-color: rgba(251, 191, 36, 0.45);
    }
    .status-abnormal {
        background: rgba(239, 68, 68, 0.12);
        border-color: rgba(248, 113, 113, 0.50);
    }
    .status-badge {
        font-size: 1.55rem;
        font-weight: 700;
        letter-spacing: 0.02em;
        margin-bottom: 0.35rem;
    }
    .pipe-wrap {
        display: flex;
        flex-wrap: wrap;
        align-items: center;
        justify-content: space-between;
        gap: 0.5rem;
        background: #111827;
        border: 1px solid #1E293B;
        border-radius: 12px;
        padding: 1rem 1.1rem;
        margin-bottom: 1.1rem;
    }
    .pipe-step {
        flex: 1 1 150px;
        background: #0F172A;
        border: 1px solid #334155;
        border-radius: 10px;
        padding: 0.65rem 0.75rem;
        text-align: center;
    }
    .pipe-step .step-num {
        font-size: 0.72rem;
        color: #38BDF8;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.06em;
    }
    .pipe-step .step-title {
        font-size: 0.92rem;
        font-weight: 600;
        color: #F1F5F9;
        margin-top: 0.15rem;
    }
    .pipe-step .step-sub {
        font-size: 0.75rem;
        color: #94A3B8;
        margin-top: 0.15rem;
    }
    .pipe-arrow {
        color: #38BDF8;
        font-size: 1.2rem;
        font-weight: 700;
    }
    .validity-note {
        font-size: 0.8rem;
        color: #94A3B8;
        border-top: 1px solid #1E293B;
        padding-top: 0.65rem;
        margin-top: 1.2rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource
def load_default_model() -> dict[str, Any]:
    return joblib.load(ARTIFACTS_DIR / "model_rf.joblib")


@st.cache_data
def load_eval_data() -> dict[str, Any]:
    return json.loads((ARTIFACTS_DIR / "evaluation.json").read_text(encoding="utf-8"))


@st.cache_data
def load_features_cache() -> pd.DataFrame:
    return pd.read_csv(ARTIFACTS_DIR / "features_cache.csv")


@st.cache_data
def load_metadata() -> pd.DataFrame:
    return pd.read_csv(DATA_DIR / "metadata.csv")


def classify_status(prob: float, t_warn: float, t_abn: float) -> tuple[str, str, str, str]:
    """Petakan skor probabilitas abnormal ke status kondisi dan saran tindakan."""
    if prob >= t_abn:
        return (
            "ABNORMAL",
            "status-abnormal",
            "🔴 Peringatan: Suara Kipas Tidak Normal",
            "Segera periksa kipas pendingin panel agar aliran udara tetap lancar dan komponen elektronika tidak kepanasan.",
        )
    if prob >= t_warn:
        return (
            "WASPADA",
            "status-waspada",
            "🟡 Waspada: Ada Perubahan Pola Suara",
            "Terdeteksi perubahan suara kipas. Sebaiknya cek kondisi debu atau putaran kipas secara berkala.",
        )
    return (
        "NORMAL",
        "status-normal",
        "🟢 Kondisi Normal — Kipas Stabil",
        "Suara kipas stabil dan teratur. Pendinginan panel elektronika bekerja normal.",
    )


def build_initial_sample_history(eval_data: dict[str, Any], bundle: dict[str, Any]) -> list[dict[str, str]]:
    """Siapkan catatan awal dari 4 sampel uji bawaan agar halaman Histori & Laporan langsung terisi rapi."""
    rows: list[dict[str, str]] = []
    t_warn = bundle.get("thresholds", {}).get("warn", 0.35)
    t_abn = bundle.get("thresholds", {}).get("abnormal", 0.65)
    now_str = datetime.now().strftime("%H:%M:%S")
    for s in eval_data.get("samples", []):
        prob = float(s.get("test_pred_prob", 0.0))
        status_lbl, _, alert_title, _ = classify_status(prob, t_warn, t_abn)
        rows.append(
            {
                "Waktu": now_str,
                "Nama File": s["filename"],
                "Sumber": "Sampel Bawaan",
                "Durasi (s)": "2.00",
                "Skor Anomali": f"{prob * 100:.1f}%",
                "Kondisi": status_lbl,
                "Peringatan": alert_title,
            }
        )
    return rows


def init_session_state(eval_data: dict[str, Any]) -> None:
    if "active_bundle" not in st.session_state:
        st.session_state["active_bundle"] = load_default_model()
    if "active_metrics_override" not in st.session_state:
        st.session_state["active_metrics_override"] = None
    if "history" not in st.session_state:
        st.session_state["history"] = build_initial_sample_history(eval_data, st.session_state["active_bundle"])
    if "logged_keys" not in st.session_state:
        st.session_state["logged_keys"] = {f"sample::{s['filename']}" for s in eval_data.get("samples", [])}


def render_sidebar(eval_data: dict[str, Any]) -> str:
    with st.sidebar:
        st.markdown(
            """
            <div class="id-card">
                <h3>🌀 Monitor Kipas Panel</h3>
                <p><strong>Muhammad Rajendra Nesha Atmaja</strong></p>
                <p>NRP 2125600002 · Kelas 2 D4 ELKA A</p>
                <p>Matematika 3 · Soal 45 · STFT + MFCC + RF</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.caption("Alur Presentasi")
        page = st.radio(
            "Alur Presentasi",
            options=[
                "1 · Uji & Prediksi Kipas",
                "2 · Konsep Matematika",
                "3 · Evaluasi Model",
                "4 · Histori & Laporan",
            ],
            label_visibility="collapsed",
        )

        st.divider()
        pm = st.session_state["active_metrics_override"] or eval_data["primary_metrics"]
        rf_model = st.session_state["active_bundle"]["model"]
        st.caption("Model Aktif")
        st.success(
            f"**Random Forest** ({rf_model.n_estimators} pohon)\n\n"
            f"Akurasi Uji: **{pm['accuracy'] * 100:.1f}%** · AUC: **{pm['roc_auc']:.3f}**"
        )
        st.caption(
            "Prototipe indikatif berbasis suara kipas (WAV 16 kHz). "
            "Bukan sertifikasi alat dan tidak memastikan jenis kerusakan fisik secara langsung."
        )
    return page


def render_prediction_page(eval_data: dict[str, Any]) -> None:
    st.title("Klasifikasi Kondisi Kipas Pendingin Panel Elektronika")
    st.caption(
        "Pilih sampel suara bawaan atau unggah rekaman suara kipas (.wav) untuk memeriksa kondisi kipas secara langsung."
    )

    samples = eval_data.get("samples", [])
    col_src, col_input, col_thr = st.columns([1.1, 2.2, 1.3], gap="medium")

    with col_src:
        source_mode = st.radio(
            "Sumber Audio",
            ["Sampel Uji Bawaan", "Unggah File WAV"],
            horizontal=False,
        )

    audio_bytes: bytes | None = None
    audio_name = ""
    audio_key = ""

    with col_input:
        if source_mode == "Sampel Uji Bawaan":
            labels = [s["display_label"] for s in samples]
            chosen_label = st.selectbox("Pilih Sampel Suara Kipas", labels)
            chosen_sample = next(s for s in samples if s["display_label"] == chosen_label)
            sample_path = ROOT / chosen_sample["path"]
            audio_bytes = sample_path.read_bytes()
            audio_name = chosen_sample["filename"]
            audio_key = f"sample::{audio_name}"
        else:
            uploaded = st.file_uploader("Unggah Rekaman Suara Kipas (.wav)", type=["wav"])
            if uploaded is not None:
                audio_bytes = uploaded.getvalue()
                audio_name = uploaded.name
                audio_key = f"upload::{audio_name}::{len(audio_bytes)}"
            else:
                st.info("Unggah file `.wav` rekaman kipas Anda, atau pilih **Sampel Uji Bawaan** untuk demo cepat.")

    with col_thr:
        with st.expander("⚙️ Batas Peringatan", expanded=False):
            t_warn = st.slider("Batas Waspada", 0.15, 0.55, 0.35, 0.05)
            t_abn = st.slider("Batas Abnormal", 0.50, 0.90, 0.65, 0.05)
            if t_warn >= t_abn:
                t_warn = max(0.10, t_abn - 0.10)

    if audio_bytes is None:
        return

    y, meta = load_and_validate_wav(audio_bytes, target_sr=TARGET_SR)
    if not meta["valid"]:
        st.error(f"Audio tidak valid: {meta['error']}")
        return

    bundle = st.session_state["active_bundle"]
    dsp_cfg = bundle["dsp_config"]
    feat_vec, _, detail = extract_feature_vector(
        y,
        sr=dsp_cfg["sr"],
        n_fft=dsp_cfg["n_fft"],
        hop_length=dsp_cfg["hop_length"],
        n_mels=dsp_cfg["n_mels"],
        n_mfcc=dsp_cfg["n_mfcc"],
    )
    prob_abn = float(bundle["model"].predict_proba(feat_vec.reshape(1, -1))[0, 1])
    status_lbl, css_cls, alert_title, recommendation = classify_status(prob_abn, t_warn, t_abn)

    # Catat file unggahan baru (atau update jika belum ada di histori)
    if audio_key not in st.session_state["logged_keys"]:
        st.session_state["history"].insert(
            0,
            {
                "Waktu": datetime.now().strftime("%H:%M:%S"),
                "Nama File": audio_name,
                "Sumber": "Unggah WAV" if source_mode == "Unggah File WAV" else "Sampel Bawaan",
                "Durasi (s)": f"{meta['duration_s']:.2f}",
                "Skor Anomali": f"{prob_abn * 100:.1f}%",
                "Kondisi": status_lbl,
                "Peringatan": alert_title,
            },
        )
        st.session_state["logged_keys"].add(audio_key)

    st.markdown("---")
    c1, c2, c3 = st.columns([1.55, 1.15, 1.3], gap="medium")

    with c1:
        st.markdown(
            f"""
            <div class="status-card {css_cls}">
                <div>
                    <div style="font-size:0.78rem; color:#94A3B8; text-transform:uppercase; letter-spacing:0.06em;">
                        Hasil Prediksi Kondisi Kipas
                    </div>
                    <div class="status-badge">{status_lbl}</div>
                    <div style="font-size:0.95rem; font-weight:600; color:#F8FAFC; margin-bottom:0.45rem;">
                        {alert_title}
                    </div>
                </div>
                <div style="font-size:0.85rem; color:#CBD5E1; line-height:1.45;">
                    {recommendation}
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with c2:
        st.plotly_chart(
            plot_probability_gauge(prob_abn, t_warn=t_warn, t_abn=t_abn),
            use_container_width=True,
            config={"displayModeBar": False},
        )

    with c3:
        st.markdown("**Validasi & Pemutar Audio**")
        st.audio(audio_bytes, format="audio/wav")
        v1, v2 = st.columns(2)
        sr_label = f"{meta['sr'] / 1000:.0f} kHz" if meta["sr"] % 1000 == 0 else f"{meta['sr'] / 1000:.1f} kHz"
        v1.metric("Frekuensi Sampling", sr_label)
        v2.metric("Durasi", f"{meta['duration_s']:.2f} s")
        st.caption(
            f"Format: WAV Valid · Kanal asli: {meta['channels']} · "
            f"RMS: {meta['rms']:.4f} · Puncak: {meta['peak']:.3f}"
        )
        for w in meta["warnings"]:
            st.warning(w, icon="⚠️")

    st.markdown("### Visualisasi Sinyal & Fitur Audio")
    tab_wave, tab_spec, tab_feat = st.tabs(
        ["📈 Gelombang & Spektrum", "🎨 Spektrogram STFT & MFCC", "📋 Ringkasan Fitur"]
    )

    with tab_wave:
        w1, w2 = st.columns(2, gap="medium")
        freqs_fft, mag_db = compute_fft_spectrum(y, sr=meta["sr"])
        with w1:
            st.plotly_chart(plot_waveform(y, meta["sr"]), use_container_width=True)
        with w2:
            st.plotly_chart(plot_fft_spectrum(freqs_fft, mag_db), use_container_width=True)

    with tab_spec:
        s1, s2 = st.columns(2, gap="medium")
        with s1:
            st.plotly_chart(
                plot_spectrogram(detail["stft_times"], detail["stft_freqs"], detail["stft_db"]),
                use_container_width=True,
            )
        with s2:
            st.plotly_chart(
                plot_mfcc_heatmap(detail["stft_times"], detail["mfcc"]),
                use_container_width=True,
            )

    with tab_feat:
        f1, f2 = st.columns([1.35, 1.0], gap="medium")
        with f1:
            st.plotly_chart(plot_mfcc_profile(detail["mfcc_mean"]), use_container_width=True)
        with f2:
            spec_sum = detail["spectral_summary"]
            summary_df = pd.DataFrame(
                [
                    {"Ciri Suara": "Energi Rata-rata Suara (RMS)", "Nilai": f"{spec_sum['RMS_Mean']:.5f}"},
                    {"Ciri Suara": "Variasi Energi Suara", "Nilai": f"{spec_sum['RMS_Std']:.5f}"},
                    {"Ciri Suara": "Pusat Frekuensi (Centroid)", "Nilai": f"{spec_sum['Spectral_Centroid']:.1f} Hz"},
                    {"Ciri Suara": "Lebar Sebaran Frekuensi", "Nilai": f"{spec_sum['Spectral_Bandwidth']:.1f} Hz"},
                    {"Ciri Suara": "Batas 85% Energi Frekuensi", "Nilai": f"{spec_sum['Spectral_Rolloff']:.1f} Hz"},
                    {"Ciri Suara": "Kerataan Spektrum (Flatness)", "Nilai": f"{spec_sum['Spectral_Flatness']:.4f}"},
                ]
            )
            st.markdown("**Ringkasan Ciri Frekuensi (Bagian dari 58 Fitur Model)**")
            st.dataframe(summary_df, use_container_width=True, hide_index=True)

    st.markdown(
        '<div class="validity-note"><strong>Catatan Validitas:</strong> Hasil merupakan prototipe indikatif '
        "untuk pemantauan awal kondisi kipas berbasis suara, bukan sertifikasi alat. Status anomali tidak otomatis "
        "mengidentifikasi jenis kerusakan fisik tertentu.</div>",
        unsafe_allow_html=True,
    )


def render_math_summary_page(eval_data: dict[str, Any]) -> None:
    st.title("Konsep Matematika 3 di Balik Sistem")
    st.caption(
        "Alur kerja sistem dan 4 poin inti Matematika 3 yang digunakan — diringkas agar mudah dijelaskan saat presentasi."
    )

    st.markdown(
        """
        <div class="pipe-wrap">
            <div class="pipe-step">
                <div class="step-num">Langkah 1</div>
                <div class="step-title">Rekam & Sampling</div>
                <div class="step-sub">WAV · 16 kHz · Mono</div>
            </div>
            <div class="pipe-arrow">→</div>
            <div class="pipe-step">
                <div class="step-num">Langkah 2</div>
                <div class="step-title">Jendela & STFT</div>
                <div class="step-sub">Hann · N=1024 · Hop=512</div>
            </div>
            <div class="pipe-arrow">→</div>
            <div class="pipe-step">
                <div class="step-num">Langkah 3</div>
                <div class="step-title">Mel & MFCC</div>
                <div class="step-sub">64 Mel → 13 DCT + Δ</div>
            </div>
            <div class="pipe-arrow">→</div>
            <div class="pipe-step">
                <div class="step-num">Langkah 4</div>
                <div class="step-title">Random Forest</div>
                <div class="step-sub">200 Pohon · Skor Gini</div>
            </div>
            <div class="pipe-arrow">→</div>
            <div class="pipe-step">
                <div class="step-num">Langkah 5</div>
                <div class="step-title">Status & Peringatan</div>
                <div class="step-sub">Normal / Waspada / Abnormal</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    row1_l, row1_r = st.columns(2, gap="medium")

    with row1_l:
        with st.container(border=True):
            st.markdown("#### 1 · Sampling & Teorema Nyquist")
            st.latex(r"f_s \ge 2 f_{\max} \quad \Rightarrow \quad f_{\text{Nyquist}} = \frac{f_s}{2}")
            st.markdown(
                "- **Pengaturan proyek:** $f_s = 16\\,\\text{kHz}$ (batas frekuensi tertinggi $8\\,\\text{kHz}$), suara mono.\n"
                "- **Fungsi pada kipas:** Menangkap suara putaran bilah kipas (~250–450 Hz) sampai bunyi gesekan "
                "frekuensi tinggi secara utuh tanpa salah baca frekuensi."
            )

    with row1_r:
        with st.container(border=True):
            st.markdown("#### 2 · Jendela Hann & STFT")
            st.latex(r"X[m,k] = \sum_{n=0}^{N-1} x[n + mH]\,w[n]\,e^{-j2\pi kn/N}")
            st.markdown(
                "- **Pengaturan proyek:** Jendela Hann, ukuran $N = 1024$ ($\\Delta f = 15.6\\,\\text{Hz}$), geser $H = 512$ ($\\Delta t = 32\\,\\text{ms}$).\n"
                "- **Fungsi pada kipas:** Memecah suara menjadi potongan waktu pendek sehingga bunyi getaran atau "
                "ketukan sesaat tetap terlihat jelas."
            )

    row2_l, row2_r = st.columns(2, gap="medium")

    with row2_l:
        with st.container(border=True):
            st.markdown("#### 3 · Skala Mel & MFCC (DCT-II)")
            st.latex(
                r"\begin{aligned}"
                r"m(f) &= 2595 \log_{10}\!\left(1 + \frac{f}{700}\right) \\"
                r"c_q &= \text{DCT-II}\!\left(\log E_{\text{mel}}\right)"
                r"\end{aligned}"
            )
            st.markdown(
                "- **Pengaturan proyek:** 64 filter Mel → 13 koefisien MFCC + perubahannya ($\\Delta$), diringkas rata-rata & simpangan (**58 fitur**).\n"
                "- **Fungsi pada kipas:** Meringkas karakter suara kipas menjadi angka fitur yang padat dan lebih tahan terhadap bising lingkungan."
            )

    with row2_r:
        with st.container(border=True):
            st.markdown("#### 4 · Random Forest & Evaluasi")
            st.latex(r"G(S) = 1 - \sum_{c} p_c^2, \qquad \hat{P}(\text{abn}) = \frac{1}{B}\sum_{b=1}^{B} p_b(\text{abn})")
            st.markdown(
                "- **Pengaturan proyek:** $B = 200$ pohon keputusan (kedalaman maks 12), dinilai lewat Confusion Matrix, F1-Score, dan ROC-AUC.\n"
                "- **Fungsi pada kipas:** Menggabungkan keputusan banyak pohon agar prediksi kondisi kipas stabil dan menghasilkan skor peringatan."
            )

    with st.expander("🎛️ Demo Singkat: Pengaruh Ukuran Jendela STFT (N)", expanded=False):
        samples = eval_data.get("samples", [])
        if samples:
            demo_sample = samples[2] if len(samples) > 2 else samples[0]
            y_demo, _ = load_and_validate_wav(ROOT / demo_sample["path"], target_sr=TARGET_SR)
            n_fft_choice = st.radio(
                "Pilih Ukuran Jendela (N):",
                options=[512, 1024, 2048],
                index=1,
                horizontal=True,
            )
            hop_choice = n_fft_choice // 2
            df_hz = TARGET_SR / n_fft_choice
            dt_ms = (n_fft_choice / TARGET_SR) * 1000.0
            m1, m2, m3 = st.columns(3)
            m1.metric("Ketelitian Frekuensi (Δf)", f"{df_hz:.2f} Hz")
            m2.metric("Durasi Potongan (Δt)", f"{dt_ms:.1f} ms")
            m3.metric("Langkah Geser (Hop)", f"{hop_choice} sampel")

            freqs, times, _, stft_db = compute_stft(y_demo, sr=TARGET_SR, n_fft=n_fft_choice, hop_length=hop_choice)
            st.plotly_chart(
                plot_spectrogram(
                    times,
                    freqs,
                    stft_db,
                    title=f"Spektrogram STFT ({demo_sample['filename']} · N={n_fft_choice}, Δf={df_hz:.1f} Hz)",
                ),
                use_container_width=True,
            )


def render_evaluation_page(eval_data: dict[str, Any]) -> None:
    st.title("Evaluasi Model & Perbandingan")
    st.caption(
        "Ringkasan ketepatan model Random Forest pada data uji, perbandingan dengan 3 model lain, "
        "ketahanan terhadap bising (SNR), serta uji variasi parameter."
    )

    pm = eval_data["primary_metrics"]
    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric("Akurasi Uji", f"{pm['accuracy'] * 100:.1f}%")
    k2.metric("Presisi", f"{pm['precision'] * 100:.1f}%")
    k3.metric("Recall", f"{pm['recall'] * 100:.1f}%")
    k4.metric("F1-Score", f"{pm['f1'] * 100:.1f}%")
    k5.metric("ROC-AUC", f"{pm['roc_auc']:.3f}")

    tab_cm, tab_comp, tab_ds = st.tabs(
        ["🎯 Confusion Matrix & Fitur", "⚖️ Perbandingan Model & Parameter", "🗂️ Data & Latih Ulang"]
    )

    with tab_cm:
        c1, c2 = st.columns(2, gap="medium")
        with c1:
            st.plotly_chart(plot_confusion_matrix(eval_data["confusion_matrix"]), use_container_width=True)
        with c2:
            roc = eval_data["roc_curve"]
            st.plotly_chart(plot_roc_curve(roc["fpr"], roc["tpr"], pm["roc_auc"]), use_container_width=True)

        st.plotly_chart(plot_feature_importance(eval_data["top_features"], top_n=10), use_container_width=True)

        cid = eval_data["cross_id"]
        st.info(
            f"**Uji pada Unit Kipas Baru ({cid['test_id']}):** Model dilatih pada 3 unit kipas (`{', '.join(cid['train_ids'])}`) "
            f"lalu diuji pada unit kipas yang belum pernah dilihat → Akurasi **{cid['accuracy'] * 100:.1f}%**, "
            f"F1-Score **{cid['f1'] * 100:.1f}%**, ROC-AUC **{cid['roc_auc']:.3f}**."
        )

    with tab_comp:
        comp_df = pd.DataFrame(eval_data["model_comparison"])
        st.plotly_chart(plot_model_comparison(comp_df), use_container_width=True)

        disp_comp = comp_df.rename(
            columns={
                "model": "Model",
                "accuracy": "Akurasi",
                "precision": "Presisi",
                "recall": "Recall",
                "f1": "F1-Score",
                "roc_auc": "ROC-AUC",
                "fit_time_s": "Waktu Latih (s)",
            }
        )[["Model", "Akurasi", "Presisi", "Recall", "F1-Score", "ROC-AUC", "Waktu Latih (s)"]]
        st.dataframe(disp_comp, use_container_width=True, hide_index=True)

        st.markdown("#### Pengaruh Tingkat Kebisingan (SNR)")
        snr_df = pd.DataFrame(eval_data["per_snr"])
        s1, s2 = st.columns([1.3, 1.0], gap="medium")
        with s1:
            st.plotly_chart(plot_snr_performance(snr_df), use_container_width=True)
        with s2:
            disp_snr = snr_df.rename(
                columns={
                    "snr_label": "Tingkat Bising",
                    "n_samples": "Jumlah Uji",
                    "accuracy": "Akurasi",
                    "f1": "F1-Score",
                    "roc_auc": "ROC-AUC",
                }
            )[["Tingkat Bising", "Jumlah Uji", "Akurasi", "F1-Score", "ROC-AUC"]]
            st.dataframe(disp_snr, use_container_width=True, hide_index=True)
            st.caption(
                "Pada kondisi sangat bising (-6 dB), suara latar lebih keras daripada suara kipas "
                "sehingga akurasi lebih menantang dibandingkan kondisi tenang (+6 dB)."
            )

        st.markdown("#### Pengaruh Pengaturan Parameter")
        p1, p2 = st.columns(2, gap="medium")
        with p1:
            st.markdown("**1. Pengaturan STFT & MFCC**")
            dsp_df = pd.DataFrame(eval_data["dsp_sweep"]).rename(
                columns={
                    "n_fft": "Jendela (N)",
                    "delta_f_hz": "Δf (Hz)",
                    "n_mfcc": "MFCC",
                    "n_features": "Jml Fitur",
                    "accuracy": "Akurasi",
                    "f1": "F1",
                    "roc_auc": "AUC",
                }
            )[["Jendela (N)", "Δf (Hz)", "MFCC", "Jml Fitur", "Akurasi", "F1", "AUC"]]
            st.dataframe(dsp_df, use_container_width=True, hide_index=True)
        with p2:
            st.markdown("**2. Pengaturan Random Forest**")
            rf_df = pd.DataFrame(eval_data["rf_sweep"]).rename(
                columns={
                    "n_estimators": "Jml Pohon",
                    "max_depth": "Kedalaman",
                    "accuracy": "Akurasi",
                    "f1": "F1",
                    "roc_auc": "AUC",
                    "fit_time_s": "Waktu (s)",
                }
            )[["Jml Pohon", "Kedalaman", "Akurasi", "F1", "AUC", "Waktu (s)"]]
            st.dataframe(rf_df, use_container_width=True, hide_index=True)

    with tab_ds:
        meta_df = load_metadata()
        ds = eval_data["dataset_summary"]
        d1, d2, d3, d4 = st.columns(4)
        d1.metric("Total Audio WAV", ds["total_clips"])
        d2.metric("Normal", ds["n_normal"])
        d3.metric("Abnormal", ds["n_abnormal"])
        d4.metric("Jumlah Fitur", ds["n_features"])

        st.plotly_chart(plot_dataset_distribution(meta_df), use_container_width=True)
        st.caption(
            "Dataset suara kipas pendingin disusun mengikuti format MIMII "
            "(4 unit kipas: `id_00`–`id_06`, 3 tingkat bising: `-6 / 0 / +6 dB`, 16 kHz, 2 detik per audio)."
        )

        st.markdown("#### Demo Latih Ulang Model (Cepat)")
        with st.form("retrain_form"):
            r1, r2, r3 = st.columns(3)
            n_est = r1.selectbox("Jumlah Pohon", [50, 100, 200, 300], index=2)
            depth_opt = r2.selectbox("Kedalaman Maksimal", ["6", "12", "None"], index=1)
            scheme = r3.selectbox("Cara Pembagian Data", ["Acak Seimbang (75% / 25%)", "Uji Unit Kipas Baru (id_06)"])
            btn_col1, btn_col2 = st.columns([1, 1])
            submit = btn_col1.form_submit_button("🚀 Latih Ulang Sekarang", type="primary")
            reset = btn_col2.form_submit_button("↩️ Kembalikan Model Bawaan")

        if reset:
            st.session_state["active_bundle"] = load_default_model()
            st.session_state["active_metrics_override"] = None
            st.success("Model dikembalikan ke pengaturan bawaan.")

        if submit:
            cache_df = load_features_cache()
            bundle = st.session_state["active_bundle"]
            feat_cols = bundle["feature_names"]
            X = cache_df[feat_cols].to_numpy(dtype=np.float32)
            y_all = cache_df["y_true"].to_numpy(dtype=int)

            if scheme.startswith("Acak"):
                tr_mask = (cache_df["split"] == "train").to_numpy()
                te_mask = (cache_df["split"] == "test").to_numpy()
            else:
                tr_mask = (cache_df["fan_id"] != "id_06").to_numpy()
                te_mask = (cache_df["fan_id"] == "id_06").to_numpy()

            depth_val = None if depth_opt == "None" else int(depth_opt)
            t0 = time.perf_counter()
            new_rf = RandomForestClassifier(
                n_estimators=int(n_est),
                max_depth=depth_val,
                min_samples_leaf=2,
                class_weight="balanced",
                random_state=42,
                n_jobs=-1,
            )
            new_rf.fit(X[tr_mask], y_all[tr_mask])
            dt = time.perf_counter() - t0
            pr = new_rf.predict_proba(X[te_mask])[:, 1]
            pred = (pr >= 0.5).astype(int)
            new_metrics = {
                "accuracy": round(float(accuracy_score(y_all[te_mask], pred)), 4),
                "precision": round(float(precision_score(y_all[te_mask], pred, zero_division=0)), 4),
                "recall": round(float(recall_score(y_all[te_mask], pred, zero_division=0)), 4),
                "f1": round(float(f1_score(y_all[te_mask], pred, zero_division=0)), 4),
                "balanced_accuracy": round(float(balanced_accuracy_score(y_all[te_mask], pred)), 4),
                "roc_auc": round(float(roc_auc_score(y_all[te_mask], pr)), 4),
            }
            new_bundle = dict(bundle)
            new_bundle["model"] = new_rf
            st.session_state["active_bundle"] = new_bundle
            st.session_state["active_metrics_override"] = new_metrics
            st.success(
                f"Model selesai dilatih dalam {dt:.2f} detik ({scheme}) → "
                f"Akurasi: **{new_metrics['accuracy'] * 100:.1f}%**, "
                f"F1: **{new_metrics['f1'] * 100:.1f}%**, ROC-AUC: **{new_metrics['roc_auc']:.3f}**."
            )


def render_history_report_page(eval_data: dict[str, Any]) -> None:
    st.title("Histori & Laporan Pengujian Sampel")
    st.caption(
        "Ringkasan hasil pengujian sampel suara kipas (sampel bawaan maupun file WAV yang Anda unggah) "
        "siap unduh dalam format CSV dan Markdown."
    )

    history_list = st.session_state["history"]
    hist_df = (
        pd.DataFrame(history_list)
        if history_list
        else pd.DataFrame(columns=["Waktu", "Nama File", "Sumber", "Durasi (s)", "Skor Anomali", "Kondisi", "Peringatan"])
    )

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Total Sampel Diuji", len(hist_df))
    m2.metric("Normal", int((hist_df["Kondisi"] == "NORMAL").sum()) if not hist_df.empty else 0)
    m3.metric("Waspada", int((hist_df["Kondisi"] == "WASPADA").sum()) if not hist_df.empty else 0)
    m4.metric("Abnormal", int((hist_df["Kondisi"] == "ABNORMAL").sum()) if not hist_df.empty else 0)

    st.subheader("1. Tabel Histori Pengujian Sampel")
    st.dataframe(hist_df, use_container_width=True, hide_index=True)

    b1, b2, _ = st.columns([1.2, 1.4, 2])
    b1.download_button(
        "📥 Unduh Histori Sampel (.csv)",
        data=hist_df.to_csv(index=False).encode("utf-8"),
        file_name="histori_sampel_kipas_nrp2.csv",
        mime="text/csv",
    )
    if b2.button("🔄 Reset ke 4 Sampel Bawaan"):
        st.session_state["history"] = build_initial_sample_history(eval_data, st.session_state["active_bundle"])
        st.session_state["logged_keys"] = {f"sample::{s['filename']}" for s in eval_data.get("samples", [])}
        st.rerun()

    st.markdown("---")
    st.subheader("2. Laporan Hasil Pengujian Sampel")
    report_md = build_sample_report(hist_df)

    st.download_button(
        "📥 Unduh Laporan Sampel (.md)",
        data=report_md.encode("utf-8"),
        file_name="laporan_sampel_kipas_nrp2_soal45.md",
        mime="text/markdown",
        type="primary",
    )

    with st.expander("📄 Pratinjau Laporan", expanded=True):
        st.markdown(report_md)


def main() -> None:
    eval_data = load_eval_data()
    init_session_state(eval_data)
    page = render_sidebar(eval_data)

    if page == "1 · Uji & Prediksi Kipas":
        render_prediction_page(eval_data)
    elif page == "2 · Konsep Matematika":
        render_math_summary_page(eval_data)
    elif page == "3 · Evaluasi Model":
        render_evaluation_page(eval_data)
    else:
        render_history_report_page(eval_data)


if __name__ == "__main__":
    main()
