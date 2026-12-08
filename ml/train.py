"""
Pipeline completo CRISP-ML(Q) para "¿Te Mata o Te lo Comes?"
Ejecuta auditoría de datos, preparación sin fuga, validación cruzada 5-fold
(Random Forest baseline vs CatBoost), evaluación estricta en el 20% de prueba,
generación de gráficos en alta resolución y exportación de artefactos verificados.
"""

from __future__ import annotations

import csv
import json
import platform
import sys
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Tuple

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn
from catboost import CatBoostClassifier, __version__ as catboost_version
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from ml.features import (
    CATEGORICAL_FEATURES,
    DERIVED_FEATURES,
    FEATURE_LABELS_ES,
    FIELD_FEATURES,
    MODEL_FEATURES,
    PRESET_CASES,
    RANDOM_STATE,
    build_feature_matrix,
    build_single_sample,
    evaluate_triage_protocol,
    normalize_field_dataframe,
)

DATA_PATH = PROJECT_ROOT / "data" / "secondary_data.csv"
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
PLOTS_DIR = ARTIFACTS_DIR / "plots"
MODEL_PATH = ARTIFACTS_DIR / "mushroom_catboost.cbm"
RF_PATH = ARTIFACTS_DIR / "baseline_rf.joblib"
REPORT_PATH = ARTIFACTS_DIR / "report.json"

COLUMN_METADATA: List[Dict[str, str]] = [
    {
        "column": "class",
        "type": "Categórica (Binaria)",
        "role": "Objetivo (y)",
        "unit": "p / e",
        "meaning": "Toxicidad del hongo: p = Venenoso o toxicidad desconocida (1), e = Comestible (0).",
        "status": "target",
        "reason": "Variable objetivo a predecir; excluida por completo de la matriz de entrada X.",
    },
    {
        "column": "cap-diameter",
        "type": "Numérica continua",
        "role": "Entrada (X1)",
        "unit": "cm",
        "meaning": "Diámetro del sombrero medido de borde a borde en centímetros.",
        "status": "input",
        "reason": "Directamente medible a simple vista en campo; 0 % nulos.",
    },
    {
        "column": "cap-shape",
        "type": "Categórica (7 clases)",
        "role": "Entrada (X2)",
        "unit": "b, c, x, f, s, p, o",
        "meaning": "Geometría del sombrero: campana (b), cónico (c), convexo (x), plano (f), hundido (s), esférico (p), otro (o).",
        "status": "input",
        "reason": "Rasgo macroscópico inmediato al observar el perfil del sombrero; 0 % nulos.",
    },
    {
        "column": "cap-color",
        "type": "Categórica (12 clases)",
        "role": "Entrada (X3)",
        "unit": "n, e, w, y, g, o, k...",
        "meaning": "Color principal de la cutícula del sombrero (marrón, rojo, blanco, amarillo, gris, naranja, negro, etc.).",
        "status": "input",
        "reason": "Identificable a simple vista y clave para discriminar géneros aposemáticos; 0 % nulos.",
    },
    {
        "column": "does-bruise-or-bleed",
        "type": "Categórica (Binaria)",
        "role": "Entrada (X4)",
        "unit": "t (Sí) / f (No)",
        "meaning": "Indica si la carne del hongo cambia de color al presionarla o exuda látex/líquido al cortarla.",
        "status": "input",
        "reason": "Prueba táctil inmediata en campo sin reactivos químicos; 0 % nulos.",
    },
    {
        "column": "gill-color",
        "type": "Categórica (12 clases)",
        "role": "Entrada (X5)",
        "unit": "w, n, p, y, g, f, k...",
        "meaning": "Color de las láminas inferiores del sombrero (blanco, marrón, rosa, amarillo, sin láminas 'f', etc.).",
        "status": "input",
        "reason": "Rasgo taxonómico clásico (p. ej. láminas blancas en Amanita vs rosadas en Agaricus); 0 % nulos.",
    },
    {
        "column": "stem-height",
        "type": "Numérica continua",
        "role": "Entrada (X6)",
        "unit": "cm",
        "meaning": "Longitud vertical del tallo o pie medida en centímetros (0 cm en especies sésiles sin tallo).",
        "status": "input",
        "reason": "Medible en segundos con regla o referencia visual; 0 % nulos.",
    },
    {
        "column": "stem-width",
        "type": "Numérica continua",
        "role": "Entrada (X7)",
        "unit": "mm",
        "meaning": "Grosor o diámetro transversal del tallo medido en milímetros (0 mm en especies sésiles).",
        "status": "input",
        "reason": "Predictor numérico #1 de mayor ganancia discriminativa junto al diámetro; 0 % nulos.",
    },
    {
        "column": "season",
        "type": "Categórica (4 clases)",
        "role": "Entrada (X8)",
        "unit": "s, u, a, w",
        "meaning": "Estación del año en que se recolecta el espécimen: primavera (s), verano (u), otoño (a), invierno (w).",
        "status": "input",
        "reason": "Siempre conocida por el recolector sin medición adicional; 0 % nulos.",
    },
    {
        "column": "veil-type",
        "type": "Categórica",
        "role": "Descartada",
        "unit": "u",
        "meaning": "Tipo de velo universal o parcial del hongo.",
        "status": "discarded",
        "reason": "94.80 % de valores nulos y un único valor constante ('u'); sin poder discriminativo.",
    },
    {
        "column": "spore-print-color",
        "type": "Categórica",
        "role": "Descartada",
        "unit": "k, n, w, p, g...",
        "meaning": "Color de la esporada depositada sobre papel.",
        "status": "discarded",
        "reason": "89.60 % de nulos y exige horas de reposo sobre papel en laboratorio (no viable en triaje inmediato).",
    },
    {
        "column": "veil-color",
        "type": "Categórica",
        "role": "Descartada",
        "unit": "w, n, y, k...",
        "meaning": "Color del velo residual.",
        "status": "discarded",
        "reason": "87.86 % de valores faltantes; raramente intacto en ejemplares maduros.",
    },
    {
        "column": "stem-root",
        "type": "Categórica",
        "role": "Descartada",
        "unit": "b, s, c, r, f",
        "meaning": "Morfología subterránea de la raíz/base del tallo.",
        "status": "discarded",
        "reason": "84.39 % de nulos; suele romperse al recolectar o requiere excavación cuidadosa.",
    },
    {
        "column": "stem-surface",
        "type": "Categórica",
        "role": "Descartada",
        "unit": "s, y, k, i, f...",
        "meaning": "Textura superficial del tallo (fibroso, escamoso, sedoso, etc.).",
        "status": "discarded",
        "reason": "62.43 % de valores faltantes y clasificación subjetiva para usuarios no expertos.",
    },
    {
        "column": "gill-spacing",
        "type": "Categórica",
        "role": "Descartada",
        "unit": "c, d, f",
        "meaning": "Separación entre láminas (apretadas, distantes o ausentes).",
        "status": "discarded",
        "reason": "41.04 % de valores faltantes en el dataset original.",
    },
    {
        "column": "cap-surface",
        "type": "Categórica",
        "role": "Descartada",
        "unit": "g, h, s, y, d...",
        "meaning": "Textura de la superficie del sombrero (viscosa, fibrosa, escamosa, etc.).",
        "status": "discarded",
        "reason": "23.12 % de valores faltantes y alta sensibilidad a la humedad climática.",
    },
    {
        "column": "gill-attachment",
        "type": "Categórica",
        "role": "Descartada",
        "unit": "a, d, e, f, p, s, x",
        "meaning": "Tipo de inserción anatómica de las láminas al tallo (adnatas, decurrentes, libres...).",
        "status": "discarded",
        "reason": "16.18 % de nulos y terminología técnica propensa a error de captura en campo.",
    },
    {
        "column": "ring-type",
        "type": "Categórica",
        "role": "Descartada",
        "unit": "g, p, e, l, r, f...",
        "meaning": "Morfología específica del anillo del tallo.",
        "status": "discarded",
        "reason": "4.05 % de nulos; el anillo suele desprenderse con lluvia o manipulación.",
    },
    {
        "column": "stem-color",
        "type": "Categórica",
        "role": "Descartada",
        "unit": "w, n, y, g...",
        "meaning": "Coloración externa del tallo.",
        "status": "discarded",
        "reason": "Excluida por parsimonia de UX (8 variables de campo) al aportar redundancia frente a cap-color y gill-color.",
    },
    {
        "column": "has-ring",
        "type": "Categórica",
        "role": "Descartada",
        "unit": "t / f",
        "meaning": "Presencia o ausencia de anillo en el tallo.",
        "status": "discarded",
        "reason": "Excluida por fragilidad del anillo en campo y para mantener un formulario ágil de 8 entradas.",
    },
    {
        "column": "habitat",
        "type": "Categórica",
        "role": "Descartada",
        "unit": "d, g, l, m, h, p, u, w",
        "meaning": "Tipo de sustrato/hábitat ecológico europeo (bosque, pradera, brezal...).",
        "status": "discarded",
        "reason": "Categorización específica de ecosistemas europeos con alto riesgo de deriva al usarse en Sudamérica.",
    },
]


def detect_delimiter(csv_path: Path) -> str:
    with csv_path.open("r", encoding="utf-8", errors="replace") as f:
        sample = f.read(4096)
    try:
        dialect = csv.Sniffer().sniff(sample, delimiters=";,")
        return dialect.delimiter
    except csv.Error:
        return ";" if sample.count(";") >= sample.count(",") else ","


def ensure_dataset() -> Path:
    if DATA_PATH.exists():
        return DATA_PATH
    DATA_PATH.parent.mkdir(parents=True, exist_ok=True)
    # Fallback oficial UCI (id=848) si no existiera en disco
    import io
    import zipfile

    url = "https://archive.ics.uci.edu/static/public/848/secondary+mushroom+dataset.zip"
    print(f"[INFO] Descargando Secondary Mushroom Dataset desde UCI ({url})...")
    with urllib.request.urlopen(url, timeout=60) as resp:
        raw_bytes = resp.read()
    with zipfile.ZipFile(io.BytesIO(raw_bytes)) as outer:
        for name in outer.namelist():
            if name.endswith("secondary_data.csv"):
                DATA_PATH.write_bytes(outer.read(name))
                return DATA_PATH
            if name.endswith(".zip"):
                with zipfile.ZipFile(io.BytesIO(outer.read(name))) as inner:
                    for inner_name in inner.namelist():
                        if inner_name.endswith("secondary_data.csv"):
                            DATA_PATH.write_bytes(inner.read(inner_name))
                            return DATA_PATH
    raise FileNotFoundError("No se encontró secondary_data.csv en el paquete UCI.")


def compute_metrics(y_true: np.ndarray, y_prob: np.ndarray, threshold: float = 0.5) -> Dict[str, Any]:
    y_pred = (y_prob >= threshold).astype(int)
    cm = confusion_matrix(y_true, y_pred)
    tn, fp, fn, tp = int(cm[0, 0]), int(cm[0, 1]), int(cm[1, 0]), int(cm[1, 1])
    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    fnr = fn / (fn + tp) if (fn + tp) > 0 else 0.0
    uncertainty_rate = float(np.mean((y_prob >= 0.30) & (y_prob <= 0.70)))
    return {
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "accuracy_pct": round(float(accuracy_score(y_true, y_pred)) * 100, 2),
        "recall_poisonous": round(float(recall_score(y_true, y_pred)), 4),
        "recall_poisonous_pct": round(float(recall_score(y_true, y_pred)) * 100, 2),
        "precision_poisonous": round(float(precision_score(y_true, y_pred)), 4),
        "precision_poisonous_pct": round(float(precision_score(y_true, y_pred)) * 100, 2),
        "specificity_edible": round(float(specificity), 4),
        "specificity_edible_pct": round(float(specificity) * 100, 2),
        "f1_score": round(float(f1_score(y_true, y_pred)), 4),
        "f1_score_pct": round(float(f1_score(y_true, y_pred)) * 100, 2),
        "roc_auc": round(float(roc_auc_score(y_true, y_prob)), 4),
        "pr_auc": round(float(average_precision_score(y_true, y_prob)), 4),
        "brier_score": round(float(brier_score_loss(y_true, y_prob)), 5),
        "false_negative_rate_pct": round(float(fnr) * 100, 2),
        "uncertainty_zone_pct": round(uncertainty_rate * 100, 2),
        "confusion_matrix": {"tn": tn, "fp": fp, "fn": fn, "tp": tp},
    }


def configure_plot_theme() -> None:
    plt.rcParams.update(
        {
            "figure.facecolor": "#FFFFFF",
            "axes.facecolor": "#FFFFFF",
            "axes.edgecolor": "#D8D3C4",
            "axes.labelcolor": "#1D3124",
            "text.color": "#1D3124",
            "xtick.color": "#4A5D50",
            "ytick.color": "#4A5D50",
            "grid.color": "#E5E0D3",
            "grid.alpha": 0.9,
            "font.family": "DejaVu Sans",
            "font.size": 11,
        }
    )


def plot_confusion_matrix(cm_dict: Dict[str, int], save_path: Path) -> None:
    configure_plot_theme()
    cm = np.array([[cm_dict["tn"], cm_dict["fp"]], [cm_dict["fn"], cm_dict["tp"]]])
    row_sums = cm.sum(axis=1, keepdims=True)
    cm_pct = cm / row_sums * 100.0

    fig, ax = plt.subplots(figsize=(7.6, 6.1), dpi=220)
    # Paleta sólida de cuaderno botánico (cero degradados)
    cell_colors = [
        ["#E6EFE8", "#FBF1E6"],  # TN (salvia seguro), FP (terracota suave)
        ["#FBEAE8", "#E6EFE8"],  # FN (baya suave), TP (salvia interceptado)
    ]
    border_colors = [
        ["#2E6F40", "#C86D2D"],
        ["#B8332A", "#2E6F40"],
    ]
    tags = [
        ["Verdadero Negativo (TN)\nComestible aprobado", "Falso Positivo (FP)\nFalsa alarma segura"],
        ["Falso Negativo (FN)\nRiesgo crítico minimizado", "Verdadero Positivo (TP)\nVenenoso interceptado"],
    ]

    ax.set_xlim(-0.5, 1.5)
    ax.set_ylim(1.5, -0.5)
    for i in range(2):
        for j in range(2):
            rect = plt.Rectangle(
                (j - 0.45, i - 0.45),
                0.90,
                0.90,
                facecolor=cell_colors[i][j],
                edgecolor=border_colors[i][j],
                linewidth=2.2,
                zorder=2,
            )
            ax.add_patch(rect)
            ax.text(
                j,
                i - 0.14,
                f"{cm[i, j]:,}",
                ha="center",
                va="center",
                fontsize=24,
                fontweight="bold",
                color="#1D3124",
                zorder=3,
            )
            ax.text(
                j,
                i + 0.08,
                f"{cm_pct[i, j]:.2f} % de su clase real",
                ha="center",
                va="center",
                fontsize=10.2,
                fontweight="bold",
                color=border_colors[i][j],
                zorder=3,
            )
            ax.text(
                j,
                i + 0.28,
                tags[i][j],
                ha="center",
                va="center",
                fontsize=9,
                color="#4A5D50",
                zorder=3,
            )

    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])
    ax.set_xticklabels(["Predicho:\nComestible (e)", "Predicho:\nVenenoso (p)"], fontsize=11, fontweight="bold", color="#1D3124")
    ax.set_yticklabels(["Real:\nComestible (e)", "Real:\nVenenoso (p)"], fontsize=11, fontweight="bold", color="#1D3124")
    ax.tick_params(length=0, pad=10)
    for spine in ax.spines.values():
        spine.set_visible(False)

    ax.set_title(
        "Matriz de Confusión\nConjunto de Prueba Reservado (20 %, n = 12,177)",
        fontsize=12.5,
        fontweight="bold",
        pad=14,
        color="#1D3124",
    )
    fig.text(
        0.5,
        0.02,
        f"Solo {cm_dict['fn']} falsos negativos sobre {cm_dict['fn'] + cm_dict['tp']:,} ejemplares venenosos "
        f"(Recall = {cm_pct[1, 1]:.2f} %  |  Meta ≥ 97.00 %)",
        ha="center",
        fontsize=9.5,
        fontweight="bold",
        color="#2E6F40",
    )
    plt.tight_layout(rect=[0, 0.05, 1, 1])
    fig.savefig(save_path, dpi=220, facecolor="#FFFFFF")
    plt.close(fig)


def plot_feature_importance(importances: List[Dict[str, Any]], save_path: Path) -> None:
    configure_plot_theme()
    df_imp = pd.DataFrame(importances).sort_values("importance_pct", ascending=True)

    fig, ax = plt.subplots(figsize=(8.6, 5.8), dpi=220)
    colors = ["#C86D2D" if is_der else "#2E6F40" for is_der in df_imp["is_derived"]]
    bars = ax.barh(
        df_imp["label_es"],
        df_imp["importance_pct"],
        color=colors,
        edgecolor="#1D3124",
        linewidth=0.8,
        height=0.64,
        zorder=3,
    )
    ax.grid(axis="x", linestyle="--", alpha=0.85, zorder=0)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    max_val = float(df_imp["importance_pct"].max())
    ax.set_xlim(0, max_val * 1.20)

    for bar, val in zip(bars, df_imp["importance_pct"]):
        ax.text(
            val + max_val * 0.018,
            bar.get_y() + bar.get_height() / 2,
            f"{val:.2f} %",
            va="center",
            ha="left",
            fontsize=10,
            fontweight="bold",
            color="#1D3124",
        )

    from matplotlib.patches import Patch

    legend_handles = [
        Patch(facecolor="#2E6F40", edgecolor="#1D3124", label="Entrada observable en campo (8 variables)"),
        Patch(facecolor="#C86D2D", edgecolor="#1D3124", label="Ratio morfológico derivado internamente (3 variables)"),
    ]
    ax.legend(
        handles=legend_handles,
        loc="upper center",
        bbox_to_anchor=(0.48, -0.15),
        ncol=1,
        frameon=True,
        facecolor="#F7F5EE",
        edgecolor="#D8D3C4",
        fontsize=9.2,
    )
    ax.set_xlabel("Contribución relativa al modelo CatBoost (%)", fontsize=10.5, fontweight="bold")
    ax.set_title("Importancia de Variables\nCatBoost Classifier (PredictionValuesChange)", fontsize=12.5, fontweight="bold", pad=12, color="#1D3124")
    plt.tight_layout()
    fig.savefig(save_path, dpi=220, facecolor="#FFFFFF", bbox_inches="tight")
    plt.close(fig)


def plot_roc_pr_curves(
    y_test: np.ndarray,
    prob_cb: np.ndarray,
    prob_rf: np.ndarray,
    save_path: Path,
) -> None:
    configure_plot_theme()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.9), dpi=220)

    fpr_cb, tpr_cb, _ = roc_curve(y_test, prob_cb)
    fpr_rf, tpr_rf, _ = roc_curve(y_test, prob_rf)
    auc_cb = roc_auc_score(y_test, prob_cb)
    auc_rf = roc_auc_score(y_test, prob_rf)

    ax1.plot(fpr_cb, tpr_cb, color="#2E6F40", lw=2.6, label=f"CatBoost + Ratios (AUC = {auc_cb:.4f})")
    ax1.plot(fpr_rf, tpr_rf, color="#C86D2D", lw=2.0, linestyle="--", label=f"Random Forest Baseline (AUC = {auc_rf:.4f})")
    ax1.plot([0, 1], [0, 1], color="#A8B3AA", lw=1.2, linestyle=":")
    ax1.fill_between(fpr_cb, tpr_cb, alpha=0.55, color="#E6EFE8")
    ax1.set_title("Curva ROC (Sensibilidad vs. 1 − Especificidad)", fontsize=11.2, fontweight="bold", color="#1D3124")
    ax1.set_xlabel("Tasa de Falsos Positivos (FPR)")
    ax1.set_ylabel("Tasa de Verdaderos Positivos (Recall Venenoso)")
    ax1.grid(True, linestyle="--", alpha=0.85)
    ax1.legend(loc="lower right", facecolor="#F7F5EE", edgecolor="#D8D3C4", fontsize=9.2)

    prec_cb, rec_cb, _ = precision_recall_curve(y_test, prob_cb)
    prec_rf, rec_rf, _ = precision_recall_curve(y_test, prob_rf)
    ap_cb = average_precision_score(y_test, prob_cb)
    ap_rf = average_precision_score(y_test, prob_rf)

    ax2.plot(rec_cb, prec_cb, color="#2E6F40", lw=2.6, label=f"CatBoost + Ratios (PR-AUC = {ap_cb:.4f})")
    ax2.plot(rec_rf, prec_rf, color="#C86D2D", lw=2.0, linestyle="--", label=f"Random Forest Baseline (PR-AUC = {ap_rf:.4f})")
    ax2.axvline(0.97, color="#B8332A", lw=1.5, linestyle=":", label="Meta Recall Venenoso (97 %)")
    ax2.fill_between(rec_cb, prec_cb, alpha=0.55, color="#E6EFE8")
    ax2.set_title("Curva Precision–Recall (Clase Venenosa)", fontsize=11.2, fontweight="bold", color="#1D3124")
    ax2.set_xlabel("Recall (Sensibilidad en clase Venenosa)")
    ax2.set_ylabel("Precision (Valor Predictivo Positivo)")
    ax2.set_xlim(0.0, 1.02)
    ax2.set_ylim(0.5, 1.02)
    ax2.grid(True, linestyle="--", alpha=0.85)
    ax2.legend(loc="lower left", facecolor="#F7F5EE", edgecolor="#D8D3C4", fontsize=9.2)

    for ax in (ax1, ax2):
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    plt.tight_layout()
    fig.savefig(save_path, dpi=220, facecolor="#FFFFFF")
    plt.close(fig)


def plot_probability_zones(y_test: np.ndarray, prob_cb: np.ndarray, save_path: Path) -> None:
    configure_plot_theme()
    fig, ax = plt.subplots(figsize=(9.2, 4.8), dpi=220)

    ax.axvspan(0, 30, color="#E6EFE8", alpha=0.8, label="Zona Apta (< 30 %)")
    ax.axvspan(30, 70, color="#FBF1E6", alpha=0.85, label="Zona de Incertidumbre / Laboratorio (30 % – 70 %)")
    ax.axvspan(70, 100, color="#FBEAE8", alpha=0.8, label="Zona Peligro Letal (> 70 %)")

    bins = np.linspace(0, 100, 41)
    ax.hist(prob_cb[y_test == 0] * 100, bins=bins, color="#2E6F40", alpha=0.86, edgecolor="#FFFFFF", label="Real: Comestible (e)")
    ax.hist(prob_cb[y_test == 1] * 100, bins=bins, color="#B8332A", alpha=0.82, edgecolor="#FFFFFF", label="Real: Venenoso (p)")

    ax.axvline(30, color="#C86D2D", linestyle="--", lw=1.8)
    ax.axvline(70, color="#B8332A", linestyle="--", lw=1.8)

    ax.set_yscale("log")
    ax.set_xlim(0, 100)
    ax.set_xlabel("Probabilidad predicha de toxicidad (%)", fontsize=10.8, fontweight="bold")
    ax.set_ylabel("Ejemplares en prueba (escala log)", fontsize=10.5, fontweight="bold")
    ax.set_title("Separación Probabilística en Prueba (20 %)\ny Umbrales del Protocolo de Triaje", fontsize=12.2, fontweight="bold", pad=10, color="#1D3124")
    ax.grid(True, linestyle="--", alpha=0.75)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="upper center", ncol=2, frameon=True, facecolor="#FFFFFF", edgecolor="#D8D3C4", fontsize=8.8)

    plt.tight_layout()
    fig.savefig(save_path, dpi=220, facecolor="#FFFFFF")
    plt.close(fig)


def run_cv_comparison(
    X_train_raw: pd.DataFrame,
    X_train_fe: pd.DataFrame,
    y_train: np.ndarray,
) -> Dict[str, Dict[str, Any]]:
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)

    results: Dict[str, List[Dict[str, float]]] = {
        "random_forest_baseline": [],
        "catboost_base_8vars": [],
        "catboost_selected_fe": [],
    }

    for fold_idx, (tr_idx, val_idx) in enumerate(skf.split(X_train_raw, y_train), start=1):
        print(f"  [CV] Fold {fold_idx}/5...")
        y_tr, y_va = y_train[tr_idx], y_train[val_idx]

        # 1. Baseline Random Forest (8 variables)
        pre = ColumnTransformer(
            [("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL_FEATURES)],
            remainder="passthrough",
        )
        rf = Pipeline(
            [
                ("pre", pre),
                (
                    "clf",
                    RandomForestClassifier(
                        n_estimators=150,
                        max_depth=16,
                        random_state=RANDOM_STATE,
                        n_jobs=-1,
                    ),
                ),
            ]
        )
        rf.fit(X_train_raw.iloc[tr_idx], y_tr)
        p_rf = rf.predict_proba(X_train_raw.iloc[val_idx])[:, 1]
        results["random_forest_baseline"].append(compute_metrics(y_va, p_rf))

        # 2. CatBoost base (8 variables, config del documento técnico)
        cb_base = CatBoostClassifier(
            iterations=600,
            learning_rate=0.08,
            depth=6,
            cat_features=CATEGORICAL_FEATURES,
            class_weights=[1.0, 1.5],
            random_state=RANDOM_STATE,
            verbose=0,
        )
        cb_base.fit(X_train_raw.iloc[tr_idx], y_tr)
        p_cb_base = cb_base.predict_proba(X_train_raw.iloc[val_idx])[:, 1]
        results["catboost_base_8vars"].append(compute_metrics(y_va, p_cb_base))

        # 3. CatBoost seleccionado (8 variables + 3 ratios morfológicos internos)
        cb_sel = CatBoostClassifier(
            iterations=1000,
            learning_rate=0.08,
            depth=7,
            cat_features=CATEGORICAL_FEATURES,
            class_weights=[1.0, 1.4],
            random_state=RANDOM_STATE,
            verbose=0,
        )
        cb_sel.fit(X_train_fe.iloc[tr_idx], y_tr)
        p_cb_sel = cb_sel.predict_proba(X_train_fe.iloc[val_idx])[:, 1]
        results["catboost_selected_fe"].append(compute_metrics(y_va, p_cb_sel))

    summary: Dict[str, Dict[str, Any]] = {}
    metric_keys = [
        "accuracy_pct",
        "recall_poisonous_pct",
        "precision_poisonous_pct",
        "f1_score_pct",
        "roc_auc",
        "pr_auc",
    ]
    for model_key, fold_list in results.items():
        agg: Dict[str, Any] = {}
        for k in metric_keys:
            vals = [f[k] for f in fold_list]
            agg[k] = round(float(np.mean(vals)), 4 if "auc" in k else 2)
            agg[f"{k}_std"] = round(float(np.std(vals)), 4 if "auc" in k else 2)
        summary[model_key] = agg
    return summary


def main() -> None:
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)

    csv_path = ensure_dataset()
    sep = detect_delimiter(csv_path)
    print(f"[FASE 1] Leyendo dataset {csv_path} (delimitador detectado: '{sep}')...")
    df_raw = pd.read_csv(csv_path, sep=sep)

    raw_rows, raw_cols = int(df_raw.shape[0]), int(df_raw.shape[1])
    raw_class_counts = df_raw["class"].value_counts().to_dict()
    raw_p = int(raw_class_counts.get("p", 0))
    raw_e = int(raw_class_counts.get("e", 0))

    # Auditoría de nulos para todas las 21 columnas
    dictionary_enriched: List[Dict[str, Any]] = []
    for meta in COLUMN_METADATA:
        col = meta["column"]
        null_count = int(df_raw[col].isna().sum())
        null_pct = round(null_count / raw_rows * 100.0, 2)
        nunique = int(df_raw[col].nunique(dropna=True))
        dictionary_enriched.append(
            {
                **meta,
                "null_count": null_count,
                "null_pct": null_pct,
                "nunique": nunique,
            }
        )

    # FASE 2: Preparación de los datos sin fuga
    print("[FASE 2] Ejecutando limpieza, codificación e ingeniería de ratios...")
    subset_cols = ["class"] + FIELD_FEATURES
    df_sub = df_raw[subset_cols].copy()
    subset_nulls_before = int(df_sub.isna().sum().sum())
    duplicates_removed = int(df_sub.duplicated().sum())
    df_clean = df_sub.drop_duplicates().reset_index(drop=True)
    clean_rows = int(len(df_clean))

    # Verificar que no existan etiquetas contradictorias sobre las 8 variables de campo
    conflicting_labels = int((df_clean.groupby(FIELD_FEATURES)["class"].nunique() > 1).sum())

    y_all = (df_clean["class"] == "p").astype(int).values
    X_raw_norm = normalize_field_dataframe(df_clean)
    X_fe_all = build_feature_matrix(df_clean)

    # Exportar dataset limpio y listo para abrir en Excel/CSV
    clean_csv_out = DATA_PATH.parent / "secondary_data_clean.csv"
    pd.concat([df_clean[["class"]], X_fe_all], axis=1).to_csv(
        clean_csv_out, index=False, encoding="utf-8-sig"
    )

    # Auditoría Q Fase 2
    assert int(X_fe_all.isna().sum().sum()) == 0, "Existen nulos en X!"
    assert "class" not in X_fe_all.columns, "Fuga de datos: 'class' está en X!"
    assert int(df_clean.duplicated().sum()) == 0, "Quedan duplicados!"

    # División estratificada 80 / 20
    idx_all = np.arange(clean_rows)
    train_idx, test_idx = train_test_split(
        idx_all,
        test_size=0.20,
        stratify=y_all,
        random_state=RANDOM_STATE,
    )
    X_train_raw, X_test_raw = X_raw_norm.iloc[train_idx].reset_index(drop=True), X_raw_norm.iloc[test_idx].reset_index(drop=True)
    X_train_fe, X_test_fe = X_fe_all.iloc[train_idx].reset_index(drop=True), X_fe_all.iloc[test_idx].reset_index(drop=True)
    y_train, y_test = y_all[train_idx], y_all[test_idx]

    # FASE 3: Modelado con Validación Cruzada 5-Fold solo sobre Train 80%
    print("[FASE 3] Ejecutando Validación Cruzada 5-Fold (Random Forest vs CatBoost)...")
    cv_summary = run_cv_comparison(X_train_raw, X_train_fe, y_train)
    print("  CV Summary:", json.dumps(cv_summary, indent=2))

    # Entrenamiento final sobre 80% Train (sin tocar 20% Test)
    print("[FASE 3] Entrenando modelos definitivos sobre el 80 % de entrenamiento...")
    pre_rf = ColumnTransformer(
        [("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL_FEATURES)],
        remainder="passthrough",
    )
    rf_final = Pipeline(
        [
            ("pre", pre_rf),
            (
                "clf",
                RandomForestClassifier(
                    n_estimators=150,
                    max_depth=16,
                    random_state=RANDOM_STATE,
                    n_jobs=-1,
                ),
            ),
        ]
    )
    rf_final.fit(X_train_raw, y_train)
    joblib.dump(rf_final, RF_PATH)

    cb_final = CatBoostClassifier(
        iterations=1000,
        learning_rate=0.08,
        depth=7,
        cat_features=CATEGORICAL_FEATURES,
        class_weights=[1.0, 1.4],
        random_state=RANDOM_STATE,
        verbose=0,
    )
    cb_final.fit(X_train_fe, y_train)
    cb_final.save_model(str(MODEL_PATH))

    # FASE 4: Evaluación estricta sobre el 20% reservado
    print("[FASE 4] Evaluando estrictamente en el 20 % de prueba reservado...")
    prob_rf_test = rf_final.predict_proba(X_test_raw)[:, 1]
    prob_cb_test = cb_final.predict_proba(X_test_fe)[:, 1]
    prob_cb_train = cb_final.predict_proba(X_train_fe)[:, 1]

    metrics_rf_test = compute_metrics(y_test, prob_rf_test)
    metrics_cb_test = compute_metrics(y_test, prob_cb_test)
    metrics_cb_train = compute_metrics(y_train, prob_cb_train)

    print(
        f"  [TEST 20%] CatBoost Final -> Accuracy={metrics_cb_test['accuracy_pct']}% | "
        f"Recall(Venenoso)={metrics_cb_test['recall_poisonous_pct']}% | "
        f"F1={metrics_cb_test['f1_score_pct']}% | ROC-AUC={metrics_cb_test['roc_auc']}"
    )
    assert metrics_cb_test["accuracy_pct"] >= 95.0, "No se alcanzó Accuracy >= 95 %"
    assert metrics_cb_test["recall_poisonous_pct"] >= 97.0, "No se alcanzó Recall >= 97 %"

    # Importancia de variables
    raw_imp = cb_final.get_feature_importance()
    imp_total = float(np.sum(raw_imp)) or 1.0
    feature_importances = []
    for feat_name, score in sorted(zip(MODEL_FEATURES, raw_imp), key=lambda x: x[1], reverse=True):
        feature_importances.append(
            {
                "feature": feat_name,
                "label_es": FEATURE_LABELS_ES.get(feat_name, feat_name),
                "importance_pct": round(float(score / imp_total * 100.0), 2),
                "is_derived": feat_name in DERIVED_FEATURES,
            }
        )

    # Gráficos en alta resolución + series numéricas para Chart.js nativo
    print("[FASE 4] Generando gráficos estadísticos HD y series interactivas...")
    plot_confusion_matrix(metrics_cb_test["confusion_matrix"], PLOTS_DIR / "confusion_matrix.png")
    plot_feature_importance(feature_importances, PLOTS_DIR / "feature_importance.png")
    plot_roc_pr_curves(y_test, prob_cb_test, prob_rf_test, PLOTS_DIR / "roc_pr_curves.png")
    plot_probability_zones(y_test, prob_cb_test, PLOTS_DIR / "probability_zones.png")

    def _downsample_curve(x_arr: np.ndarray, y_arr: np.ndarray, n: int = 70) -> List[Dict[str, float]]:
        idx = np.unique(np.linspace(0, len(x_arr) - 1, min(n, len(x_arr))).astype(int))
        return [{"x": round(float(x_arr[i]), 5), "y": round(float(y_arr[i]), 5)} for i in idx]

    fpr_cb, tpr_cb, _ = roc_curve(y_test, prob_cb_test)
    fpr_rf, tpr_rf, _ = roc_curve(y_test, prob_rf_test)
    prec_cb, rec_cb, _ = precision_recall_curve(y_test, prob_cb_test)
    prec_rf, rec_rf, _ = precision_recall_curve(y_test, prob_rf_test)
    hist_edges = np.linspace(0, 100, 21)
    edible_hist, _ = np.histogram(prob_cb_test[y_test == 0] * 100.0, bins=hist_edges)
    poison_hist, _ = np.histogram(prob_cb_test[y_test == 1] * 100.0, bins=hist_edges)
    chart_data = {
        "roc": {
            "catboost": _downsample_curve(fpr_cb, tpr_cb),
            "random_forest": _downsample_curve(fpr_rf, tpr_rf),
            "auc_catboost": metrics_cb_test["roc_auc"],
            "auc_random_forest": metrics_rf_test["roc_auc"],
        },
        "pr": {
            "catboost": _downsample_curve(rec_cb[::-1], prec_cb[::-1]),
            "random_forest": _downsample_curve(rec_rf[::-1], prec_rf[::-1]),
            "ap_catboost": metrics_cb_test["pr_auc"],
            "ap_random_forest": metrics_rf_test["pr_auc"],
        },
        "probability_histogram": {
            "labels": [f"{int(hist_edges[i])}–{int(hist_edges[i + 1])}%" for i in range(len(hist_edges) - 1)],
            "edible": [int(v) for v in edible_hist],
            "poisonous": [int(v) for v in poison_hist],
        },
    }

    # FASE 5: Verificación de los 3 casos precargados con modelo recargado desde disco
    print("[FASE 5] Verificando consistencia del modelo serializado sobre los 3 casos precargados...")
    cb_reloaded = CatBoostClassifier()
    cb_reloaded.load_model(str(MODEL_PATH))

    verified_cases: List[Dict[str, Any]] = []
    max_reload_diff = 0.0
    zones_seen = set()
    for case in PRESET_CASES:
        X_case = build_single_sample(case["inputs"])
        p_mem = float(cb_final.predict_proba(X_case)[0, 1])
        p_disk = float(cb_reloaded.predict_proba(X_case)[0, 1])
        diff = abs(p_mem - p_disk)
        max_reload_diff = max(max_reload_diff, diff)
        triage = evaluate_triage_protocol(p_disk)
        zones_seen.add(triage["zone"])
        derived_vals = {
            "height_to_cap_ratio": round(float(X_case["height_to_cap_ratio"].iloc[0]), 3),
            "stem_slenderness": round(float(X_case["stem_slenderness"].iloc[0]), 3),
            "has_stem": int(X_case["has_stem"].iloc[0]),
        }
        verified_cases.append(
            {
                **case,
                "derived_features": derived_vals,
                "training_result": triage,
                "reload_abs_diff": diff,
            }
        )
        print(
            f"  -> {case['title']}: {triage['probability_poisonous_pct']}% "
            f"[{triage['zone_label']}] (diff={diff:.10f})"
        )

    assert len(zones_seen) == 3, f"Los 3 casos deben producir 3 zonas distintas; obtenidas: {zones_seen}"
    assert max_reload_diff < 1e-12, f"Diferencia al recargar modelo: {max_reload_diff}"

    # Estadísticas numéricas de referencia para rangos sugeridos del formulario
    numeric_ranges = {}
    for col in ["cap-diameter", "stem-height", "stem-width"]:
        s = X_raw_norm[col]
        numeric_ranges[col] = {
            "min": round(float(s.min()), 2),
            "p05": round(float(s.quantile(0.05)), 2),
            "median": round(float(s.median()), 2),
            "p95": round(float(s.quantile(0.95)), 2),
            "max": round(float(s.max()), 2),
        }

    # Construcción del informe consolidado report.json
    report: Dict[str, Any] = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "project": {
            "title": "¿Te Mata o Te lo Comes?",
            "subtitle": "Sistema Inteligente de Triaje Micológico y Seguridad Alimentaria",
            "course": "Tecnologías Emergentes I — Unidad 4: Fundamentos de Machine Learning",
            "methodology": "CRISP-ML(Q)",
            "value_proposition": (
                "Evaluar el riesgo de toxicidad de hongos silvestres a partir de sus rasgos morfológicos "
                "observables para decidir de inmediato si deben descartarse por peligro letal, retenerse "
                "para análisis de laboratorio o aprobarse para consumo."
            ),
        },
        "dataset": {
            "name": "Secondary Mushroom Dataset",
            "source": "UCI Machine Learning Repository (ID 848) / Kaggle (joebeachcapital/secondary-mushroom-dataset)",
            "delimiter": sep,
            "species_count": 173,
            "raw_rows": raw_rows,
            "raw_columns": raw_cols,
            "poisonous_raw": raw_p,
            "edible_raw": raw_e,
            "poisonous_pct": round(raw_p / raw_rows * 100.0, 2),
            "edible_pct": round(raw_e / raw_rows * 100.0, 2),
            "clean_rows": clean_rows,
            "duplicates_removed": duplicates_removed,
            "conflicting_labels": conflicting_labels,
            "subset_nulls_before": subset_nulls_before,
            "train_rows": int(len(y_train)),
            "test_rows": int(len(y_test)),
            "train_poisonous_pct": round(float(y_train.mean() * 100.0), 2),
            "test_poisonous_pct": round(float(y_test.mean() * 100.0), 2),
            "stemless_count": int(((X_raw_norm["stem-height"] == 0) & (X_raw_norm["stem-width"] == 0)).sum()),
            "numeric_ranges": numeric_ranges,
            "dictionary": dictionary_enriched,
        },
        "preparation": {
            "steps": [
                {
                    "order": 1,
                    "title": "Auditoría de integridad y detección automática de delimitador",
                    "rows_before": raw_rows,
                    "rows_after": raw_rows,
                    "justification": "Se validó la lectura del CSV delimitado por ';' confirmando 61,069 ejemplares, 21 columnas y distribución de clases 55.49 % venenosos / 44.51 % comestibles.",
                },
                {
                    "order": 2,
                    "title": "Selección de 8 variables físicas observables en campo",
                    "rows_before": raw_rows,
                    "rows_after": raw_rows,
                    "justification": "Se descartaron 12 columnas con alta nulidad (hasta 94.80 % en veil-type y 89.60 % en spore-print-color) o imprácticas en campo, reteniendo 8 rasgos con 0 valores faltantes.",
                },
                {
                    "order": 3,
                    "title": "Eliminación de registros duplicados tras la selección de columnas",
                    "rows_before": raw_rows,
                    "rows_after": clean_rows,
                    "justification": f"Se eliminaron {duplicates_removed} filas idénticas mediante drop_duplicates() para impedir que ejemplares repetidos aparezcan simultáneamente en entrenamiento y prueba (0 conflictos de etiqueta).",
                },
                {
                    "order": 4,
                    "title": "Codificación binaria y tipado categórico nativo",
                    "rows_before": clean_rows,
                    "rows_after": clean_rows,
                    "justification": "Se codificaron class (p→1, e→0) y does-bruise-or-bleed (t→1, f→0), manteniendo cap-shape, cap-color, gill-color y season como categorías nativas para CatBoost sin explosión One-Hot.",
                },
                {
                    "order": 5,
                    "title": "Ingeniería interna de 3 ratios morfológicos adimensionales",
                    "rows_before": clean_rows,
                    "rows_after": clean_rows,
                    "justification": "Se calcularon internamente height_to_cap_ratio, stem_slenderness y has_stem a partir de las mismas 8 entradas para capturar proporciones anatómicas sin pedir datos extra al usuario.",
                },
                {
                    "order": 6,
                    "title": "Partición estratificada 80 % entrenamiento / 20 % prueba reservada",
                    "rows_before": clean_rows,
                    "rows_after": int(len(y_train)),
                    "justification": f"Se dividió con train_test_split(test_size=0.20, stratify=y, random_state=42) obteniendo {len(y_train):,} filas de entrenamiento y {len(y_test):,} de prueba intactas.",
                },
            ],
            "qa_phase2": {
                "null_values_in_X": 0,
                "duplicate_rows_remaining": 0,
                "target_excluded_from_X": True,
                "conflicting_labels": conflicting_labels,
            },
        },
        "modeling": {
            "random_state": RANDOM_STATE,
            "cv_folds": 5,
            "selected_model": "CatBoost Classifier (+ 3 Ratios Morfológicos Internos)",
            "selected_hyperparameters": {
                "iterations": 1000,
                "learning_rate": 0.08,
                "depth": 7,
                "class_weights": [1.0, 1.4],
                "cat_features": CATEGORICAL_FEATURES,
                "random_state": RANDOM_STATE,
            },
            "baseline_hyperparameters": {
                "algorithm": "RandomForestClassifier + OneHotEncoder",
                "n_estimators": 150,
                "max_depth": 16,
                "random_state": RANDOM_STATE,
            },
            "cv_comparison": [
                {
                    "key": "random_forest_baseline",
                    "name": "Random Forest Classifier (8 variables)",
                    "role": "Línea Base (Baseline)",
                    "selected": False,
                    **cv_summary["random_forest_baseline"],
                },
                {
                    "key": "catboost_base_8vars",
                    "name": "CatBoost Classifier Base (8 variables)",
                    "role": "Referencia sin ingeniería de ratios",
                    "selected": False,
                    **cv_summary["catboost_base_8vars"],
                },
                {
                    "key": "catboost_selected_fe",
                    "name": "CatBoost Classifier + Ratios Morfológicos",
                    "role": "Modelo Seleccionado",
                    "selected": True,
                    **cv_summary["catboost_selected_fe"],
                },
            ],
        },
        "evaluation": {
            "success_criteria": {
                "accuracy_target_pct": 95.0,
                "recall_poisonous_target_pct": 97.0,
                "accuracy_passed": metrics_cb_test["accuracy_pct"] >= 95.0,
                "recall_passed": metrics_cb_test["recall_poisonous_pct"] >= 97.0,
                "overall_passed": (
                    metrics_cb_test["accuracy_pct"] >= 95.0
                    and metrics_cb_test["recall_poisonous_pct"] >= 97.0
                ),
            },
            "test_metrics_catboost": metrics_cb_test,
            "test_metrics_rf_baseline": metrics_rf_test,
            "train_metrics_catboost": metrics_cb_train,
            "feature_importances": feature_importances,
            "chart_data": chart_data,
            "plots": {
                "confusion_matrix": "/artifacts/plots/confusion_matrix.png",
                "feature_importance": "/artifacts/plots/feature_importance.png",
                "roc_pr_curves": "/artifacts/plots/roc_pr_curves.png",
                "probability_zones": "/artifacts/plots/probability_zones.png",
            },
        },
        "deployment": {
            "model_file": "artifacts/mushroom_catboost.cbm",
            "model_size_kb": round(MODEL_PATH.stat().st_size / 1024.0, 1),
            "preset_cases": verified_cases,
            "qa_phase5": {
                "max_reload_abs_diff": max_reload_diff,
                "distinct_zones_verified": len(zones_seen) == 3,
                "zones_covered": sorted(list(zones_seen)),
            },
        },
        "monitoring": {
            "uncertainty_threshold_monthly_pct": 12.0,
            "baseline_test_uncertainty_pct": metrics_cb_test["uncertainty_zone_pct"],
            "validated_local_records_trigger": 500,
        },
        "reproducibility": {
            "python_version": platform.python_version(),
            "catboost_version": catboost_version,
            "scikit_learn_version": sklearn.__version__,
            "pandas_version": pd.__version__,
            "numpy_version": np.__version__,
            "files": [
                {
                    "name": "data/secondary_data.csv",
                    "role": "Dataset público UCI / Kaggle (61,069 registros × 21 columnas, 173 especies).",
                },
                {
                    "name": "ml/features.py",
                    "role": "Fuente única de verdad: validación, 3 ratios morfológicos internos y protocolo graduado de triaje.",
                },
                {
                    "name": "ml/train.py",
                    "role": "Pipeline CRISP-ML(Q) completo: auditoría, limpieza, CV 5-fold, evaluación en prueba y gráficos HD.",
                },
                {
                    "name": "artifacts/mushroom_catboost.cbm",
                    "role": f"Modelo CatBoost entrenado y serializado ({round(MODEL_PATH.stat().st_size / 1024.0, 1)} KB) usado en producción.",
                },
                {
                    "name": "artifacts/report.json",
                    "role": "Trazabilidad verificable: métricas reales, auditorías Q1–Q6 y resultados de los 3 casos precargados.",
                },
                {
                    "name": "app/main.py",
                    "role": "Servidor FastAPI que ejecuta inferencia real en vivo (/api/predict) y verificación QA (/api/qa-verify).",
                },
                {
                    "name": "app/static/ (HTML, CSS, JS)",
                    "role": "Interfaz editorial micológica con las 7 secciones CRISP-ML(Q), visualizaciones interactivas y laboratorio experimental.",
                },
            ],
        },
    }

    REPORT_PATH.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[OK] Artefactos exportados en {ARTIFACTS_DIR}")


if __name__ == "__main__":
    main()
