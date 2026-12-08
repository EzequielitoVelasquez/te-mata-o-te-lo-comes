"""
Genera la versión estática 100 % funcional del proyecto en `docs/` para GitHub Pages,
exportando el modelo CatBoost real (`mushroom_catboost.cbm`) a un JSON compacto
evaluado con exactitud en el navegador mediante `catboost-browser.js`.
"""

from __future__ import annotations

import importlib.util
import json
import math
import shutil
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict, List

import pandas as pd
from catboost import CatBoostClassifier, Pool

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from ml.features import (
    CAP_COLORS,
    CAP_SHAPES,
    CATEGORICAL_FEATURES,
    GILL_COLORS,
    MODEL_FEATURES,
    PRESET_CASES,
    SEASONS,
    build_single_sample,
)

ARTIFACTS_DIR = ROOT_DIR / "artifacts"
DATA_DIR = ROOT_DIR / "data"
STATIC_SRC_DIR = ROOT_DIR / "app" / "static"
DOCS_DIR = ROOT_DIR / "docs"
DOCS_DATA_DIR = DOCS_DIR / "static-data"


def _ctr_type_code(ctr_type: str) -> int:
    if ctr_type in ("BinarizedTargetMeanValue", "FloatTargetMeanValue"):
        return 0
    if ctr_type in ("Counter", "FeatureFreq"):
        return 1
    if ctr_type == "Buckets":
        return 2
    return 3


def export_catboost_to_browser_json(model_path: Path, clean_csv_path: Path, out_json_path: Path) -> Dict[str, Any]:
    model = CatBoostClassifier()
    model.load_model(str(model_path))

    df = pd.read_csv(clean_csv_path)
    X = df[model.feature_names_]
    pool = Pool(X, cat_features=model.get_cat_feature_indices())

    with tempfile.TemporaryDirectory() as tmpdir:
        py_export = Path(tmpdir) / "cb_exported.py"
        model.save_model(str(py_export), format="python", pool=pool)

        spec = importlib.util.spec_from_file_location("cb_exported", str(py_export))
        if spec is None or spec.loader is None:
            raise RuntimeError("No se pudo importar el evaluador exportado por CatBoost.")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)

        cm = mod.catboost_model

        # Verificar exactitud del exportador Python de CatBoost frente a predict_proba en los 3 presets
        max_py_diff = 0.0
        for preset in PRESET_CASES:
            sample_df = build_single_sample(preset["inputs"])
            cb_prob = float(model.predict_proba(sample_df)[0, 1])

            float_cols = [c for c in MODEL_FEATURES if c not in CATEGORICAL_FEATURES]
            float_vals = [float(sample_df.iloc[0][c]) for c in float_cols]
            cat_vals = [str(sample_df.iloc[0][c]) for c in CATEGORICAL_FEATURES]
            raw = float(mod.apply_catboost_model(float_vals, cat_vals))
            exp_prob = 1.0 / (1.0 + math.exp(-raw))
            max_py_diff = max(max_py_diff, abs(cb_prob - exp_prob))

        if max_py_diff > 1e-6:
            raise RuntimeError(f"Diferencia inesperada en exportador CatBoost: {max_py_diff}")

        # Empaquetar estructura compacta para catboost-browser.js
        ctr_data_out: Dict[str, Any] = {}
        compressed_ctrs_out: List[Dict[str, Any]] = []
        used_ctrs_count = 0

        if hasattr(cm, "model_ctrs") and cm.model_ctrs.used_model_ctrs_count > 0:
            used_ctrs_count = int(cm.model_ctrs.used_model_ctrs_count)
            for base_hash, table in cm.model_ctrs.ctr_data.learn_ctrs.items():
                mh_flat: List[int] = []
                for item in table.ctr_mean_history:
                    mh_flat.append(int(item.sum))
                    mh_flat.append(int(item.count))
                ctr_data_out[str(base_hash)] = {
                    "h": [[str(k), int(v)] for k, v in table.index_hash_viewer.items()],
                    "tc": int(table.target_classes_count),
                    "cd": int(table.counter_denominator),
                    "mh": mh_flat,
                    "tot": [int(x) for x in table.ctr_total],
                }

            for group in cm.model_ctrs.compressed_model_ctrs:
                proj = group.projection
                bi_list = [
                    [int(b.bin_index), 1 if b.check_value_equal else 0, int(b.value)]
                    for b in proj.binarized_indexes
                ]
                ctrs_list = [
                    [
                        str(c.base_hash),
                        _ctr_type_code(str(c.base_ctr_type)),
                        int(c.target_border_idx),
                        float(c.prior_num),
                        float(c.prior_denom),
                        float(c.shift),
                        float(c.scale),
                    ]
                    for c in group.model_ctrs
                ]
                compressed_ctrs_out.append(
                    {
                        "ci": [int(x) for x in proj.transposed_cat_feature_indexes],
                        "bi": bi_list,
                        "ctrs": ctrs_list,
                    }
                )

        # Aplanar leaf_values (dimensión 1 -> 1 float por hoja) con 7 decimales (sin pérdida visible)
        leaves_flat = [round(float(lv[0]), 7) for lv in cm.leaf_values]

        payload: Dict[str, Any] = {
            "float_feature_count": int(cm.float_feature_count),
            "cat_feature_count": int(cm.cat_feature_count),
            "binary_feature_count": int(cm.binary_feature_count),
            "tree_count": int(cm.tree_count),
            "scale": float(cm.scale),
            "bias": float(cm.biases[0]),
            "float_idx": [int(x) for x in cm.float_features_index],
            "float_borders": [[round(float(b), 7) for b in borders] for borders in cm.float_feature_borders],
            "cat_idx": [int(x) for x in cm.cat_features_index],
            "cat_hashes": {str(k): int(v) for k, v in mod.cat_features_hashes.items()},
            "oh_cat_idx": [int(x) for x in cm.one_hot_cat_feature_index],
            "oh_hash_vals": [[int(v) for v in vals] for vals in cm.one_hot_hash_values],
            "used_ctrs_count": used_ctrs_count,
            "ctr_borders": [[round(float(b), 7) for b in borders] for borders in getattr(cm, "ctr_feature_borders", [])],
            "ctr_data": ctr_data_out,
            "compressed_ctrs": compressed_ctrs_out,
            "tree_depth": [int(x) for x in cm.tree_depth],
            "split_border": [int(x) for x in cm.tree_split_border],
            "split_feature": [int(x) for x in cm.tree_split_feature_index],
            "split_xor": [int(x) for x in cm.tree_split_xor_mask],
            "leaves": leaves_flat,
        }

    out_json_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_json_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, separators=(",", ":"), ensure_ascii=False)

    return {
        "max_py_diff": max_py_diff,
        "json_size_kb": round(out_json_path.stat().st_size / 1024.0, 1),
        "tree_count": payload["tree_count"],
        "leaf_count": len(leaves_flat),
    }


def build_docs_bundle() -> None:
    if DOCS_DIR.exists():
        shutil.rmtree(DOCS_DIR)
    DOCS_DATA_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Exportar modelo CatBoost para navegador
    stats = export_catboost_to_browser_json(
        ARTIFACTS_DIR / "mushroom_catboost.cbm",
        DATA_DIR / "secondary_data_clean.csv",
        DOCS_DATA_DIR / "catboost_model.json",
    )
    print(f"[OK] catboost_model.json generado ({stats['json_size_kb']} KB, {stats['tree_count']} árboles, diff={stats['max_py_diff']:.2e})")

    # 2. Generar docs/static-data/report.json (idéntico a /api/metadata con form_options) y copiar artefactos descargables
    raw_report = json.loads((ARTIFACTS_DIR / "report.json").read_text(encoding="utf-8"))
    static_report = {
        **raw_report,
        "form_options": {
            "cap_shapes": CAP_SHAPES,
            "cap_colors": CAP_COLORS,
            "gill_colors": GILL_COLORS,
            "seasons": SEASONS,
        },
    }
    (DOCS_DATA_DIR / "report.json").write_text(
        json.dumps(static_report, ensure_ascii=False, separators=(",", ":")),
        encoding="utf-8",
    )
    shutil.copy2(ARTIFACTS_DIR / "report.json", DOCS_DATA_DIR / "metrics.json")
    shutil.copy2(DATA_DIR / "secondary_data_clean.csv", DOCS_DATA_DIR / "secondary_data_clean.csv")
    shutil.copy2(ARTIFACTS_DIR / "mushroom_catboost.cbm", DOCS_DATA_DIR / "mushroom_catboost.cbm")

    # 3. Copiar CSS y JS
    shutil.copy2(STATIC_SRC_DIR / "styles.css", DOCS_DIR / "styles.css")
    shutil.copy2(STATIC_SRC_DIR / "app.js", DOCS_DIR / "app.js")
    shutil.copy2(STATIC_SRC_DIR / "catboost-browser.js", DOCS_DIR / "catboost-browser.js")

    # 4. Generar docs/index.html adaptado a rutas relativas + modo estático para GitHub Pages
    html = (STATIC_SRC_DIR / "index.html").read_text(encoding="utf-8")
    html = html.replace('href="/static/styles.css', 'href="./styles.css')
    html = html.replace('src="/static/catboost-browser.js', 'src="./catboost-browser.js')
    html = html.replace('src="/static/app.js', 'src="./app.js')
    html = html.replace('href="/api/download/dataset-clean"', 'href="./static-data/secondary_data_clean.csv"')
    html = html.replace('href="/api/download/metrics"', 'href="./static-data/metrics.json"')
    html = html.replace('href="/api/download/model"', 'href="./static-data/mushroom_catboost.cbm"')

    # Activar modo estático antes de cargar app.js (evita un 404 innecesario a /api/metadata en GitHub Pages)
    html = html.replace(
        '<script src="./catboost-browser.js',
        '<script>window.__STATIC_MODE__ = true;</script>\n  <script src="./catboost-browser.js',
    )
    (DOCS_DIR / "index.html").write_text(html, encoding="utf-8")

    # 5. Evitar procesamiento Jekyll en GitHub Pages
    (DOCS_DIR / ".nojekyll").write_text("", encoding="utf-8")
    print(f"[OK] Sitio estático listo en {DOCS_DIR}")


if __name__ == "__main__":
    build_docs_bundle()
