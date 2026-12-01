"""Train STFT + MFCC + Random Forest model, run comparisons & parameter sweeps, and save artifacts."""

from __future__ import annotations

import json
import shutil
import sys
import time
from datetime import datetime
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.dsp import TARGET_SR, extract_feature_vector, load_and_validate_wav  # noqa: E402

DATA_DIR = ROOT / "data"
METADATA_PATH = DATA_DIR / "metadata.csv"
SAMPLES_DIR = DATA_DIR / "samples"
ARTIFACTS_DIR = ROOT / "artifacts"

DEFAULT_DSP = {
    "sr": TARGET_SR,
    "n_fft": 1024,
    "hop_length": 512,
    "n_mels": 64,
    "n_mfcc": 13,
    "include_delta": True,
    "include_spectral": True,
}


def extract_dataset_features(
    meta_df: pd.DataFrame,
    n_fft: int = 1024,
    hop_length: int = 512,
    n_mels: int = 64,
    n_mfcc: int = 13,
) -> tuple[np.ndarray, list[str]]:
    X_list: list[np.ndarray] = []
    feat_names: list[str] = []
    for rel_path in meta_df["filepath"]:
        wav_path = ROOT / rel_path
        y, info = load_and_validate_wav(wav_path, target_sr=TARGET_SR)
        if not info["valid"]:
            raise RuntimeError(f"WAV invalid: {wav_path} ({info['error']})")
        vec, names, _ = extract_feature_vector(
            y,
            sr=TARGET_SR,
            n_fft=n_fft,
            hop_length=hop_length,
            n_mels=n_mels,
            n_mfcc=n_mfcc,
            include_delta=True,
            include_spectral=True,
        )
        X_list.append(vec)
        feat_names = names
    return np.vstack(X_list), feat_names


def compute_metrics(y_true: np.ndarray, y_prob: np.ndarray, threshold: float = 0.5) -> dict[str, float]:
    y_pred = (y_prob >= threshold).astype(int)
    auc = float(roc_auc_score(y_true, y_prob)) if len(np.unique(y_true)) > 1 else 0.0
    return {
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "f1": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        "balanced_accuracy": round(float(balanced_accuracy_score(y_true, y_pred)), 4),
        "roc_auc": round(auc, 4),
    }


def main() -> None:
    if not METADATA_PATH.exists():
        raise FileNotFoundError(f"Metadata not found: {METADATA_PATH}. Run scripts/generate_dataset.py first.")

    meta_df = pd.read_csv(METADATA_PATH)
    print(f"Loaded metadata: {len(meta_df)} clips ({(meta_df['y_true'] == 0).sum()} normal, {(meta_df['y_true'] == 1).sum()} abnormal)")

    # Stratified split on label + snr_db (75% train / 25% test)
    strat_key = meta_df["label"].astype(str) + "_" + meta_df["snr_db"].astype(str)
    train_idx, test_idx = train_test_split(
        meta_df.index.to_numpy(),
        test_size=0.25,
        stratify=strat_key,
        random_state=42,
    )
    meta_df["split"] = "train"
    meta_df.loc[test_idx, "split"] = "test"
    meta_df.to_csv(METADATA_PATH, index=False)

    print("Extracting default STFT + MFCC + Delta + Spectral features...")
    t0 = time.perf_counter()
    X_all, feat_names = extract_dataset_features(
        meta_df,
        n_fft=DEFAULT_DSP["n_fft"],
        hop_length=DEFAULT_DSP["hop_length"],
        n_mels=DEFAULT_DSP["n_mels"],
        n_mfcc=DEFAULT_DSP["n_mfcc"],
    )
    print(f"Extracted {X_all.shape[1]} features for {X_all.shape[0]} clips in {time.perf_counter() - t0:.2f}s")

    y_all = meta_df["y_true"].to_numpy(dtype=int)
    X_train, y_train = X_all[train_idx], y_all[train_idx]
    X_test, y_test = X_all[test_idx], y_all[test_idx]
    test_meta = meta_df.loc[test_idx].reset_index(drop=True)

    # Primary model: Random Forest
    rf = RandomForestClassifier(
        n_estimators=200,
        max_depth=12,
        min_samples_leaf=2,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1,
    )
    t_fit = time.perf_counter()
    rf.fit(X_train, y_train)
    rf_fit_s = round(time.perf_counter() - t_fit, 3)

    y_prob = rf.predict_proba(X_test)[:, 1]
    y_pred = (y_prob >= 0.5).astype(int)
    primary_metrics = compute_metrics(y_test, y_prob)
    cm = confusion_matrix(y_test, y_pred).tolist()
    fpr, tpr, _ = roc_curve(y_test, y_prob)

    print(
        f"Primary Random Forest Test Metrics -> "
        f"Acc: {primary_metrics['accuracy']:.4f}, Prec: {primary_metrics['precision']:.4f}, "
        f"Rec: {primary_metrics['recall']:.4f}, F1: {primary_metrics['f1']:.4f}, AUC: {primary_metrics['roc_auc']:.4f}"
    )
    print(f"Confusion Matrix (rows=true [norm,abn], cols=pred [norm,abn]): {cm}")

    # Top-15 Feature Importances
    imp_order = np.argsort(rf.feature_importances_)[::-1][:15]
    top_features = [
        {"feature": feat_names[i], "importance": round(float(rf.feature_importances_[i]), 5)}
        for i in imp_order
    ]

    # Per-SNR breakdown
    per_snr = []
    for snr_db in [-6, 0, 6]:
        mask = (test_meta["snr_db"] == snr_db).to_numpy()
        m = compute_metrics(y_test[mask], y_prob[mask])
        per_snr.append(
            {
                "snr_db": snr_db,
                "snr_label": f"{snr_db:+d} dB" if snr_db != 0 else "0 dB",
                "n_samples": int(mask.sum()),
                **m,
            }
        )
    print("Per-SNR Test Performance:", [(r["snr_label"], r["accuracy"], r["roc_auc"]) for r in per_snr])

    # Per-Fan-ID breakdown
    per_id = []
    for fid in sorted(test_meta["fan_id"].unique()):
        mask = (test_meta["fan_id"] == fid).to_numpy()
        m = compute_metrics(y_test[mask], y_prob[mask])
        per_id.append({"fan_id": fid, "n_samples": int(mask.sum()), **m})

    # Cross-ID Generalization (Train on id_00, id_02, id_04 -> Test on unseen id_06)
    cid_train_mask = (meta_df["fan_id"] != "id_06").to_numpy()
    cid_test_mask = (meta_df["fan_id"] == "id_06").to_numpy()
    rf_cid = RandomForestClassifier(
        n_estimators=200,
        max_depth=12,
        min_samples_leaf=2,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1,
    )
    rf_cid.fit(X_all[cid_train_mask], y_all[cid_train_mask])
    cid_prob = rf_cid.predict_proba(X_all[cid_test_mask])[:, 1]
    cross_id_metrics = compute_metrics(y_all[cid_test_mask], cid_prob)
    print(f"Cross-ID (Unseen id_06) -> Acc: {cross_id_metrics['accuracy']:.4f}, F1: {cross_id_metrics['f1']:.4f}, AUC: {cross_id_metrics['roc_auc']:.4f}")

    # Model Comparison (4 classifiers on identical STFT+MFCC features & split)
    models = {
        "Random Forest (Utama)": rf,
        "SVM (RBF)": Pipeline(
            [
                ("scaler", StandardScaler()),
                ("clf", SVC(kernel="rbf", C=1.5, probability=True, class_weight="balanced", random_state=42)),
            ]
        ),
        "k-NN (k=5)": Pipeline(
            [
                ("scaler", StandardScaler()),
                ("clf", KNeighborsClassifier(n_neighbors=5, weights="distance")),
            ]
        ),
        "Logistic Regression": Pipeline(
            [
                ("scaler", StandardScaler()),
                ("clf", LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42)),
            ]
        ),
    }
    model_comparison = []
    for name, mdl in models.items():
        if name == "Random Forest (Utama)":
            fit_t = rf_fit_s
            prob_m = y_prob
        else:
            ts = time.perf_counter()
            mdl.fit(X_train, y_train)
            fit_t = round(time.perf_counter() - ts, 3)
            prob_m = mdl.predict_proba(X_test)[:, 1]
        m = compute_metrics(y_test, prob_m)
        model_comparison.append({"model": name, "fit_time_s": fit_t, **m})

    # Parameter Sweep 1: RF Hyperparameters (n_estimators x max_depth)
    rf_sweep = []
    for n_est in [50, 100, 200, 300]:
        for depth in [6, 12, None]:
            ts = time.perf_counter()
            clf = RandomForestClassifier(
                n_estimators=n_est,
                max_depth=depth,
                min_samples_leaf=2,
                class_weight="balanced",
                random_state=42,
                n_jobs=-1,
            )
            clf.fit(X_train, y_train)
            ft = round(time.perf_counter() - ts, 3)
            pr = clf.predict_proba(X_test)[:, 1]
            m = compute_metrics(y_test, pr)
            rf_sweep.append(
                {
                    "n_estimators": n_est,
                    "max_depth": "None" if depth is None else str(depth),
                    "fit_time_s": ft,
                    **m,
                }
            )

    # Parameter Sweep 2: DSP Feature Extraction (n_fft x n_mfcc)
    dsp_sweep = []
    for n_fft in [512, 1024, 2048]:
        hop = n_fft // 2
        for n_mfcc in [13, 20]:
            X_s, f_s = extract_dataset_features(meta_df, n_fft=n_fft, hop_length=hop, n_mels=64, n_mfcc=n_mfcc)
            clf = RandomForestClassifier(
                n_estimators=200,
                max_depth=12,
                min_samples_leaf=2,
                class_weight="balanced",
                random_state=42,
                n_jobs=-1,
            )
            clf.fit(X_s[train_idx], y_train)
            pr = clf.predict_proba(X_s[test_idx])[:, 1]
            m = compute_metrics(y_test, pr)
            dsp_sweep.append(
                {
                    "n_fft": n_fft,
                    "hop_length": hop,
                    "delta_f_hz": round(TARGET_SR / n_fft, 2),
                    "n_mfcc": n_mfcc,
                    "n_features": len(f_s),
                    **m,
                }
            )

    # Copy 4 held-out test samples into data/samples/ (strictly from test split!)
    SAMPLES_DIR.mkdir(parents=True, exist_ok=True)
    test_with_prob = test_meta.copy()
    test_with_prob["pred_prob"] = y_prob

    def _pick_sample(df_sub: pd.DataFrame, prefer_high_prob: bool | None = None) -> pd.Series:
        if df_sub.empty:
            return test_with_prob.iloc[0]
        if prefer_high_prob is True:
            return df_sub.sort_values("pred_prob", ascending=False).iloc[0]
        if prefer_high_prob is False:
            return df_sub.sort_values("pred_prob", ascending=True).iloc[0]
        return df_sub.iloc[0]

    sample_specs = [
        (
            "sample_normal_6dB.wav",
            "Kipas Normal (+6 dB · Lingkungan Tenang)",
            _pick_sample(test_with_prob[(test_with_prob["label"] == "normal") & (test_with_prob["snr_db"] == 6)], prefer_high_prob=False),
        ),
        (
            "sample_normal_neg6dB.wav",
            "Kipas Normal (-6 dB · Bising Panel Tinggi)",
            _pick_sample(test_with_prob[(test_with_prob["label"] == "normal") & (test_with_prob["snr_db"] == -6)], prefer_high_prob=False),
        ),
        (
            "sample_abnormal_highfreq_0dB.wav",
            "Kipas Abnormal (0 dB · Pola Bising Frekuensi Tinggi)",
            _pick_sample(
                test_with_prob[
                    (test_with_prob["label"] == "abnormal")
                    & (test_with_prob["snr_db"] == 0)
                    & (test_with_prob["anomaly_type"] == "highfreq_roughness")
                ],
                prefer_high_prob=True,
            ),
        ),
        (
            "sample_abnormal_rattle_6dB.wav",
            "Kipas Abnormal (+6 dB · Pola Getaran/Rattle)",
            _pick_sample(
                test_with_prob[
                    (test_with_prob["label"] == "abnormal")
                    & (test_with_prob["snr_db"] == 6)
                    & (test_with_prob["anomaly_type"].isin(["intermittent_rattle", "shaft_imbalance"]))
                ],
                prefer_high_prob=True,
            ),
        ),
    ]

    sample_catalog = []
    for out_name, display_label, row in sample_specs:
        src_path = ROOT / row["filepath"]
        dst_path = SAMPLES_DIR / out_name
        shutil.copy2(src_path, dst_path)
        sample_catalog.append(
            {
                "filename": out_name,
                "path": f"data/samples/{out_name}",
                "display_label": display_label,
                "true_label": str(row["label"]),
                "fan_id": str(row["fan_id"]),
                "snr_db": int(row["snr_db"]),
                "anomaly_type": str(row["anomaly_type"]),
                "test_pred_prob": round(float(row["pred_prob"]), 4),
            }
        )

    # Persist artifacts
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    bundle = {
        "model": rf,
        "feature_names": feat_names,
        "dsp_config": DEFAULT_DSP,
        "thresholds": {"warn": 0.35, "abnormal": 0.65},
        "trained_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    }
    joblib.dump(bundle, ARTIFACTS_DIR / "model_rf.joblib")

    # Save cached features for fast live retraining in Streamlit
    feat_df = pd.DataFrame(X_all, columns=feat_names)
    cache_df = pd.concat(
        [meta_df[["filepath", "filename", "fan_id", "snr_db", "snr_label", "label", "y_true", "split", "anomaly_type"]], feat_df],
        axis=1,
    )
    cache_df.to_csv(ARTIFACTS_DIR / "features_cache.csv", index=False)

    eval_payload = {
        "trained_at": bundle["trained_at"],
        "dsp_config": DEFAULT_DSP,
        "rf_params": {"n_estimators": 200, "max_depth": 12, "min_samples_leaf": 2, "class_weight": "balanced"},
        "dataset_summary": {
            "total_clips": int(len(meta_df)),
            "n_normal": int((meta_df["y_true"] == 0).sum()),
            "n_abnormal": int((meta_df["y_true"] == 1).sum()),
            "n_train": int(len(train_idx)),
            "n_test": int(len(test_idx)),
            "n_features": int(len(feat_names)),
            "fan_ids": sorted(meta_df["fan_id"].unique().tolist()),
            "snr_levels": [-6, 0, 6],
            "sr": TARGET_SR,
            "duration_s": 2.0,
        },
        "primary_metrics": primary_metrics,
        "confusion_matrix": cm,
        "roc_curve": {
            "fpr": [round(float(x), 5) for x in fpr],
            "tpr": [round(float(x), 5) for x in tpr],
        },
        "top_features": top_features,
        "per_snr": per_snr,
        "per_id": per_id,
        "cross_id": {
            "train_ids": ["id_00", "id_02", "id_04"],
            "test_id": "id_06",
            **cross_id_metrics,
        },
        "model_comparison": model_comparison,
        "rf_sweep": rf_sweep,
        "dsp_sweep": dsp_sweep,
        "samples": sample_catalog,
    }
    (ARTIFACTS_DIR / "evaluation.json").write_text(json.dumps(eval_payload, indent=2), encoding="utf-8")
    print(f"Saved model & evaluation artifacts to {ARTIFACTS_DIR}")


if __name__ == "__main__":
    main()
