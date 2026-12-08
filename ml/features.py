"""
Fuente única de verdad para las 8 variables de campo, codificaciones micológicas,
ingeniería de ratios morfológicos internos y lógica de triaje operativo.
"""

from __future__ import annotations

from typing import Any, Dict, List
import numpy as np
import pandas as pd

RANDOM_STATE: int = 42

FIELD_FEATURES: List[str] = [
    "cap-diameter",
    "cap-shape",
    "cap-color",
    "does-bruise-or-bleed",
    "gill-color",
    "stem-height",
    "stem-width",
    "season",
]

CATEGORICAL_FEATURES: List[str] = [
    "cap-shape",
    "cap-color",
    "gill-color",
    "season",
]

DERIVED_FEATURES: List[str] = [
    "height_to_cap_ratio",
    "stem_slenderness",
    "has_stem",
]

MODEL_FEATURES: List[str] = FIELD_FEATURES + DERIVED_FEATURES

FEATURE_LABELS_ES: Dict[str, str] = {
    "cap-diameter": "Diámetro del sombrero (cm)",
    "cap-shape": "Forma del sombrero",
    "cap-color": "Color del sombrero",
    "does-bruise-or-bleed": "¿Se magulla o sangra?",
    "gill-color": "Color de las láminas",
    "stem-height": "Altura del tallo (cm)",
    "stem-width": "Grosor del tallo (mm)",
    "season": "Estación de hallazgo",
    "height_to_cap_ratio": "Ratio Altura / Diámetro (derivado)",
    "stem_slenderness": "Índice de esbeltez del tallo (derivado)",
    "has_stem": "Presencia de tallo (derivado)",
}

CAP_SHAPES: Dict[str, str] = {
    "x": "Convexo",
    "f": "Plano",
    "b": "Campana",
    "c": "Cónico",
    "s": "Hundido",
    "p": "Esférico",
    "o": "Otro / Irregular",
}

CAP_COLORS: Dict[str, Dict[str, str]] = {
    "n": {"label": "Marrón", "hex": "#8B5A2B"},
    "e": {"label": "Rojo", "hex": "#C83E37"},
    "w": {"label": "Blanco", "hex": "#F1EFEA"},
    "y": {"label": "Amarillo", "hex": "#E2B93B"},
    "g": {"label": "Gris", "hex": "#8A9294"},
    "o": {"label": "Naranja", "hex": "#D97736"},
    "k": {"label": "Negro", "hex": "#2B2D2F"},
    "p": {"label": "Rosa", "hex": "#D98A9C"},
    "u": {"label": "Púrpura", "hex": "#7D5BA6"},
    "b": {"label": "Beige / Ante", "hex": "#CBB695"},
    "r": {"label": "Verde", "hex": "#5E8C61"},
    "l": {"label": "Azul", "hex": "#4E78A0"},
}

GILL_COLORS: Dict[str, Dict[str, str]] = {
    "w": {"label": "Blanco", "hex": "#F1EFEA"},
    "n": {"label": "Marrón", "hex": "#8B5A2B"},
    "p": {"label": "Rosa", "hex": "#D98A9C"},
    "y": {"label": "Amarillo", "hex": "#E2B93B"},
    "g": {"label": "Gris", "hex": "#8A9294"},
    "k": {"label": "Negro", "hex": "#2B2D2F"},
    "o": {"label": "Naranja", "hex": "#D97736"},
    "e": {"label": "Rojo", "hex": "#C83E37"},
    "u": {"label": "Púrpura", "hex": "#7D5BA6"},
    "b": {"label": "Beige / Ante", "hex": "#CBB695"},
    "r": {"label": "Verde", "hex": "#5E8C61"},
    "f": {"label": "Sin láminas (poros/liso)", "hex": "#66706A"},
}

SEASONS: Dict[str, str] = {
    "s": "Primavera",
    "u": "Verano",
    "a": "Otoño",
    "w": "Invierno",
}

PRESET_CASES: List[Dict[str, Any]] = [
    {
        "id": "amanita",
        "badge": "Riesgo Alto",
        "title": "Caso 1 — Perfil Amanita",
        "subtitle": "Sombrero rojo convexo, láminas blancas y tallo alto en otoño",
        "expected_zone": "danger",
        "inputs": {
            "cap-diameter": 9.5,
            "cap-shape": "x",
            "cap-color": "e",
            "does-bruise-or-bleed": "f",
            "gill-color": "w",
            "stem-height": 12.0,
            "stem-width": 18.0,
            "season": "a",
        },
        "explanation": (
            "Sombrero rojo brillante convexo (9.5 cm), láminas blancas, tallo alto (12.0 cm) "
            "sin magulladura al corte recolectado en otoño: combinación morfológica altamente "
            "asociada a especies tóxicas del género Amanita (como Amanita muscaria)."
        ),
        "calibration_note": None,
    },
    {
        "id": "ambiguo",
        "badge": "Riesgo Moderado",
        "title": "Caso 2 — Perfil Ambiguo",
        "subtitle": "Hongo marrón plano que oxida al corte, láminas marrones en verano",
        "expected_zone": "warning",
        "inputs": {
            "cap-diameter": 10.5,
            "cap-shape": "f",
            "cap-color": "n",
            "does-bruise-or-bleed": "t",
            "gill-color": "n",
            "stem-height": 8.0,
            "stem-width": 14.0,
            "season": "u",
        },
        "explanation": (
            "Ejemplar marrón de sombrero plano y láminas marrones que exuda u oxida al corte en verano. "
            "En esta talla intermedia se solapan géneros comestibles y especies tóxicas (como Cortinarius "
            "o Boletales nocivos), situando la estimación en Zona de Incertidumbre (30 % – 70 %)."
        ),
        "calibration_note": (
            "Nota empírica: se mantuvieron exactamente los 5 rasgos categóricos del caso de diseño "
            "(plano, marrón, sangra=Sí, láminas marrones, verano) y se calibraron las dimensiones "
            "métricas (10.5 cm / 8.0 cm / 14.0 mm) a la frontera real de ambigüedad observada en "
            "secondary_data.csv (las tallas pequeñas 5.0/6.5/10.0 superan el 96 % de toxicidad histórica)."
        ),
    },
    {
        "id": "champinon",
        "badge": "Riesgo Bajo",
        "title": "Caso 3 — Champiñón Silvestre",
        "subtitle": "Sombrero blanco convexo, láminas rosadas y tallo robusto en primavera",
        "expected_zone": "safe",
        "inputs": {
            "cap-diameter": 7.0,
            "cap-shape": "x",
            "cap-color": "w",
            "does-bruise-or-bleed": "f",
            "gill-color": "p",
            "stem-height": 5.5,
            "stem-width": 14.0,
            "season": "s",
        },
        "explanation": (
            "Sombrero blanco convexo (7.0 cm), láminas rosadas, tallo compacto y robusto "
            "(5.5 cm de alto × 14.0 mm de grosor) sin oxidación al corte en primavera: "
            "patrón clásico de especies comestibles del género Agaricus."
        ),
        "calibration_note": None,
    },
]


def normalize_field_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """Estandariza tipos y codifica does-bruise-or-bleed (t->1, f->0) sin alterar columnas originales."""
    out = df[FIELD_FEATURES].copy()
    out["cap-diameter"] = pd.to_numeric(out["cap-diameter"], errors="raise").astype(float)
    out["stem-height"] = pd.to_numeric(out["stem-height"], errors="raise").astype(float)
    out["stem-width"] = pd.to_numeric(out["stem-width"], errors="raise").astype(float)

    bruise_series = out["does-bruise-or-bleed"]
    if pd.api.types.is_numeric_dtype(bruise_series) and not pd.api.types.is_bool_dtype(bruise_series):
        out["does-bruise-or-bleed"] = bruise_series.astype(int)
    else:
        out["does-bruise-or-bleed"] = (
            bruise_series.astype(str).str.strip().str.lower().isin(["t", "1", "true", "si", "sí"])
        ).astype(int)

    for col in CATEGORICAL_FEATURES:
        out[col] = out[col].astype(str).str.strip().str.lower()

    return out


def engineer_morphological_features(df_norm: pd.DataFrame) -> pd.DataFrame:
    """
    Calcula 3 rasgos morfológicos adimensionales derivados internamente a partir de las 8 entradas:
      - height_to_cap_ratio: proporción altura del tallo / diámetro del sombrero (cm/cm)
      - stem_slenderness: índice de esbeltez del tallo = altura (cm) / grosor (cm)
      - has_stem: indicador binario de presencia de tallo (> 0) para especies sésiles
    """
    X = df_norm[FIELD_FEATURES].copy()
    stem_width_cm = X["stem-width"] / 10.0
    X["height_to_cap_ratio"] = np.round(
        X["stem-height"] / np.maximum(X["cap-diameter"], 0.1), 6
    )
    X["stem_slenderness"] = np.round(
        np.where(stem_width_cm > 0.0, X["stem-height"] / np.maximum(stem_width_cm, 0.05), 0.0),
        6,
    )
    X["has_stem"] = ((X["stem-height"] > 0.0) & (X["stem-width"] > 0.0)).astype(int)
    return X[MODEL_FEATURES]


def build_feature_matrix(df: pd.DataFrame) -> pd.DataFrame:
    """Aplica normalización + ingeniería de rasgos morfológicos para entrenamiento o inferencia."""
    return engineer_morphological_features(normalize_field_dataframe(df))


def build_single_sample(payload: Dict[str, Any]) -> pd.DataFrame:
    """Construye un DataFrame de 1 fila listo para CatBoost a partir del payload de la API."""
    row = {
        "cap-diameter": float(payload["cap-diameter"]),
        "cap-shape": str(payload["cap-shape"]).strip().lower(),
        "cap-color": str(payload["cap-color"]).strip().lower(),
        "does-bruise-or-bleed": str(payload["does-bruise-or-bleed"]).strip().lower(),
        "gill-color": str(payload["gill-color"]).strip().lower(),
        "stem-height": float(payload["stem-height"]),
        "stem-width": float(payload["stem-width"]),
        "season": str(payload["season"]).strip().lower(),
    }
    return build_feature_matrix(pd.DataFrame([row]))


def evaluate_triage_protocol(prob_poisonous: float) -> Dict[str, Any]:
    """
    Traduce la probabilidad de toxicidad (0.0 a 1.0) en el protocolo graduado
    de seguridad alimentaria definido en Fase 1 y Fase 5 de CRISP-ML(Q).
    """
    pct = round(float(prob_poisonous) * 100.0, 2)
    predicted_class = "Venenoso / No Recomendado" if prob_poisonous >= 0.5 else "Comestible"
    predicted_code = "p" if prob_poisonous >= 0.5 else "e"

    if pct > 70.0:
        return {
            "probability_poisonous": round(float(prob_poisonous), 6),
            "probability_poisonous_pct": pct,
            "probability_edible_pct": round(100.0 - pct, 2),
            "predicted_class": predicted_class,
            "predicted_code": predicted_code,
            "zone": "danger",
            "zone_label": "PELIGRO LETAL — Descartar de inmediato",
            "badge": "Riesgo Alto (> 70 %)",
            "action_title": "Descartar de inmediato y descontaminar",
            "action_detail": (
                "Prohibir terminantemente el consumo. Desechar el espécimen de forma segura "
                "y lavar a fondo manos, cuchillos, cestas y cualquier utensilio que haya tenido contacto."
            ),
            "protocol_steps": [
                "No probar, oler de cerca ni mezclar con otros hongos recolectados.",
                "Descartar el espécimen fuera del alcance de niños y mascotas.",
                "Lavar manos y utensilios con abundante agua y jabón.",
            ],
        }
    if pct >= 30.0:
        return {
            "probability_poisonous": round(float(prob_poisonous), 6),
            "probability_poisonous_pct": pct,
            "probability_edible_pct": round(100.0 - pct, 2),
            "predicted_class": "Incertidumbre / Retener para Revisión",
            "predicted_code": predicted_code,
            "zone": "warning",
            "zone_label": "ZONA DE INCERTIDUMBRE — Cuarentena y Laboratorio",
            "badge": "Riesgo Moderado (30 % – 70 %)",
            "action_title": "No ingerir; conservar para análisis micológico",
            "action_detail": (
                "No ingerir bajo ninguna circunstancia. Conservar el ejemplar completo (incluyendo base del tallo) "
                "en una bolsa de papel ventilada o cesta separada y remitirlo a evaluación micológica especializada."
            ),
            "protocol_steps": [
                "Aislar en bolsa de papel transpirable (nunca plástico sellado).",
                "Fotografiar sombrero, láminas, base del tallo y sustrato de hallazgo.",
                "Consultar a un micólogo certificado o laboratorio de bromatología.",
            ],
        }
    return {
        "probability_poisonous": round(float(prob_poisonous), 6),
        "probability_poisonous_pct": pct,
        "probability_edible_pct": round(100.0 - pct, 2),
        "predicted_class": predicted_class,
        "predicted_code": predicted_code,
        "zone": "safe",
        "zone_label": "APTO PARA CONSUMO — Aprobado con verificación visual",
        "badge": "Riesgo Bajo (< 30 %)",
        "action_title": "Autorizar aprovechamiento tras verificación y cocción",
        "action_detail": (
            "Perfil morfológico compatible con especies comestibles. Autorizar su aprovechamiento gastronómico "
            "únicamente tras una verificación visual de frescura, lavado cuidadoso y cocción estándar completa."
        ),
        "protocol_steps": [
            "Confirmar ausencia de larvas, descomposición o mezcla con ejemplares distintos.",
            "Limpiar restos de tierra y lavar adecuadamente antes de preparar.",
            "Cocinar completamente; nunca consumir hongos silvestres crudos.",
        ],
    }
