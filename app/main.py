"""
Servidor FastAPI para "¿Te Mata o Te lo Comes? — Sistema Inteligente de Triaje Micológico".
Sirve la aplicación web editorial, los gráficos reales generados en entrenamiento y los
endpoints de inferencia real en vivo con CatBoost (.cbm) y verificación QA de Fase 5.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Any, Dict, Literal

from catboost import CatBoostClassifier
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from ml.features import (
    CAP_COLORS,
    CAP_SHAPES,
    GILL_COLORS,
    PRESET_CASES,
    SEASONS,
    build_single_sample,
    evaluate_triage_protocol,
)

ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
PLOTS_DIR = ARTIFACTS_DIR / "plots"
MODEL_PATH = ARTIFACTS_DIR / "mushroom_catboost.cbm"
REPORT_PATH = ARTIFACTS_DIR / "report.json"
CLEAN_CSV_PATH = PROJECT_ROOT / "data" / "secondary_data_clean.csv"
STATIC_DIR = Path(__file__).resolve().parent / "static"

app = FastAPI(
    title="¿Te Mata o Te lo Comes? — API de Triaje Micológico CRISP-ML(Q)",
    version="1.0.0",
    description="Inferencia en vivo con CatBoost Classifier para evaluación probabilística de toxicidad en hongos silvestres.",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.middleware("http")
async def disable_static_cache(request, call_next):
    response = await call_next(request)
    if request.url.path == "/" or request.url.path.startswith("/static/"):
        response.headers["Cache-Control"] = "no-store, no-cache, must-revalidate, max-age=0"
        response.headers["Pragma"] = "no-cache"
    return response

# Estado cargado en memoria al iniciar
_model: CatBoostClassifier | None = None
_report_cache: Dict[str, Any] | None = None


def get_model() -> CatBoostClassifier:
    global _model
    if _model is None:
        if not MODEL_PATH.exists():
            raise RuntimeError(f"Modelo no encontrado en {MODEL_PATH}. Ejecute 'python ml/train.py'.")
        clf = CatBoostClassifier()
        clf.load_model(str(MODEL_PATH))
        _model = clf
    return _model


def get_report() -> Dict[str, Any]:
    global _report_cache
    if _report_cache is None:
        if not REPORT_PATH.exists():
            raise RuntimeError(f"Informe no encontrado en {REPORT_PATH}. Ejecute 'python ml/train.py'.")
        _report_cache = json.loads(REPORT_PATH.read_text(encoding="utf-8"))
    return _report_cache


class MushroomInput(BaseModel):
    cap_diameter: float = Field(..., alias="cap-diameter", ge=0.1, le=80.0, description="Diámetro del sombrero (cm)")
    cap_shape: Literal["x", "f", "b", "c", "s", "p", "o"] = Field(..., alias="cap-shape")
    cap_color: Literal["n", "e", "w", "y", "g", "o", "k", "p", "u", "b", "r", "l"] = Field(..., alias="cap-color")
    does_bruise_or_bleed: Literal["t", "f"] = Field(..., alias="does-bruise-or-bleed")
    gill_color: Literal["w", "n", "p", "y", "g", "k", "o", "e", "u", "b", "r", "f"] = Field(..., alias="gill-color")
    stem_height: float = Field(..., alias="stem-height", ge=0.0, le=50.0, description="Altura del tallo (cm)")
    stem_width: float = Field(..., alias="stem-width", ge=0.0, le=120.0, description="Grosor del tallo (mm)")
    season: Literal["s", "u", "a", "w"] = Field(..., alias="season")

    model_config = {"populate_by_name": True}


@app.on_event("startup")
def _startup() -> None:
    if MODEL_PATH.exists():
        get_model()
    if REPORT_PATH.exists():
        get_report()


@app.get("/api/health")
def health() -> Dict[str, Any]:
    return {
        "status": "ok",
        "model_loaded": MODEL_PATH.exists(),
        "report_loaded": REPORT_PATH.exists(),
    }


@app.get("/api/report")
@app.get("/api/metadata")
def api_report() -> JSONResponse:
    try:
        report = get_report()
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    return JSONResponse(
        content={
            **report,
            "form_options": {
                "cap_shapes": CAP_SHAPES,
                "cap_colors": CAP_COLORS,
                "gill_colors": GILL_COLORS,
                "seasons": SEASONS,
            },
        }
    )


@app.post("/api/predict")
def api_predict(payload: MushroomInput) -> Dict[str, Any]:
    try:
        model = get_model()
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc

    raw_dict = payload.model_dump(by_alias=True)
    X_sample = build_single_sample(raw_dict)
    prob_poisonous = float(model.predict_proba(X_sample)[0, 1])
    triage = evaluate_triage_protocol(prob_poisonous)

    derived = {
        "height_to_cap_ratio": round(float(X_sample["height_to_cap_ratio"].iloc[0]), 3),
        "stem_slenderness": round(float(X_sample["stem_slenderness"].iloc[0]), 3),
        "has_stem": int(X_sample["has_stem"].iloc[0]),
    }

    # Identificar si coincide con alguno de los 3 casos precargados
    matched_case_id = None
    for c in PRESET_CASES:
        if all(
            (abs(float(raw_dict[k]) - float(v)) < 1e-6 if isinstance(v, (int, float)) else str(raw_dict[k]) == str(v))
            for k, v in c["inputs"].items()
        ):
            matched_case_id = c["id"]
            break

    return {
        "inputs": raw_dict,
        "derived_features": derived,
        "matched_preset_id": matched_case_id,
        **triage,
    }


@app.get("/api/qa-verify")
def api_qa_verify() -> Dict[str, Any]:
    """
    Control de Calidad (Q) — Fase 5 en tiempo real:
    Ejecuta los 3 casos precargados sobre el modelo cargado en producción y los
    compara cifra por cifra contra las probabilidades registradas durante el entrenamiento.
    """
    model = get_model()
    report = get_report()
    training_cases = report["deployment"]["preset_cases"]

    comparisons = []
    max_diff = 0.0
    all_zones_match = True
    distinct_zones = set()

    for tc in training_cases:
        X_case = build_single_sample(tc["inputs"])
        live_prob = float(model.predict_proba(X_case)[0, 1])
        live_triage = evaluate_triage_protocol(live_prob)
        train_prob = float(tc["training_result"]["probability_poisonous"])
        diff = abs(live_prob - train_prob)
        max_diff = max(max_diff, diff)
        zone_match = live_triage["zone"] == tc["training_result"]["zone"]
        all_zones_match = all_zones_match and zone_match
        distinct_zones.add(live_triage["zone"])
        comparisons.append(
            {
                "id": tc["id"],
                "title": tc["title"],
                "training_pct": tc["training_result"]["probability_poisonous_pct"],
                "live_pct": live_triage["probability_poisonous_pct"],
                "abs_diff": diff,
                "zone": live_triage["zone"],
                "zone_label": live_triage["zone_label"],
                "exact_match": diff < 1e-6 and zone_match,
            }
        )

    return {
        "verified": (max_diff < 1e-6 and all_zones_match and len(distinct_zones) == 3),
        "max_abs_diff": max_diff,
        "distinct_zones_count": len(distinct_zones),
        "cases": comparisons,
    }


@app.get("/api/download/report")
@app.get("/api/download/metrics")
def download_report() -> FileResponse:
    if not REPORT_PATH.exists():
        raise HTTPException(status_code=404, detail="report.json no disponible.")
    return FileResponse(
        path=str(REPORT_PATH),
        filename="metrics.json",
        media_type="application/json",
    )


@app.get("/api/download/model")
def download_model() -> FileResponse:
    if not MODEL_PATH.exists():
        raise HTTPException(status_code=404, detail="mushroom_catboost.cbm no disponible.")
    return FileResponse(
        path=str(MODEL_PATH),
        filename="mushroom_catboost.cbm",
        media_type="application/octet-stream",
    )


@app.get("/api/download/dataset-clean")
def download_clean_dataset() -> FileResponse:
    if not CLEAN_CSV_PATH.exists():
        raise HTTPException(status_code=404, detail="secondary_data_clean.csv no disponible.")
    return FileResponse(
        path=str(CLEAN_CSV_PATH),
        filename="secondary_data_clean.csv",
        media_type="text/csv; charset=utf-8",
    )


# Montar artefactos visuales y frontend estático
if PLOTS_DIR.exists():
    app.mount("/artifacts/plots", StaticFiles(directory=str(PLOTS_DIR)), name="plots")
else:
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    app.mount("/artifacts/plots", StaticFiles(directory=str(PLOTS_DIR)), name="plots")

app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


@app.get("/")
def serve_index() -> FileResponse:
    return FileResponse(str(STATIC_DIR / "index.html"))


if __name__ == "__main__":
    import uvicorn

    port = int(os.environ.get("PORT", "8000"))
    uvicorn.run("app.main:app", host="0.0.0.0", port=port, reload=False)
