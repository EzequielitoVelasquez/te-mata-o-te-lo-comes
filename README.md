# ¿Te Mata o Te lo Comes? — Sistema Inteligente de Triaje Micológico y Seguridad Alimentaria

Aplicación web de apoyo a la toma de decisiones desarrollada bajo la metodología **CRISP-ML(Q)** (incluyendo los 6 controles de calidad **Q1–Q6**) para la asignatura **Tecnologías Emergentes I — Unidad 4: Fundamentos de Machine Learning**.

- **Sitio publicado (GitHub Pages):** https://ezequielitovelasquez.github.io/te-mata-o-te-lo-comes/
- **Repositorio:** https://github.com/EzequielitoVelasquez/te-mata-o-te-lo-comes

---

## Equipo de Desarrollo

- Alessandro Junior Aranda Choque
- Alan Jesus Sandoval Mamani
- Eduardo Gabriel Viscarra Quisbert
- Ezequiel Adrian Velasquez Cordova

---

## Propuesta de Valor

> *Evaluar el riesgo de toxicidad de hongos silvestres a partir de sus rasgos morfológicos observables para decidir de inmediato si deben descartarse por peligro letal, retenerse para análisis de laboratorio o aprobarse para consumo.*

---

## Métricas Verificadas (Conjunto de Prueba 20 %, `n = 12,177`)

| Métrica | Meta (Fase 1) | Resultado CatBoost (+3 ratios) |
| --- | --- | --- |
| **Recall Venenoso** | ≥ 97.00 % | **99.02 %** (`FN = 66`) |
| **Accuracy Global** | ≥ 95.00 % | **98.54 %** |
| **F1-Score (Venenoso)** | — | **98.68 %** |
| **ROC-AUC / PR-AUC** | — | **0.9991 / 0.9993** |

---

## Arquitectura del Proyecto

```text
te-mata-o-te-lo-comes/
├── data/
│   ├── secondary_data.csv           # Secondary Mushroom Dataset (UCI ID 848 / Kaggle: 61,069 × 21)
│   └── secondary_data_clean.csv     # Dataset limpio y depurado (60,884 × 12, UTF-8 BOM para Excel)
├── ml/
│   ├── features.py                  # Fuente única de verdad: validación, 3 ratios morfológicos y protocolo graduado
│   ├── train.py                     # Pipeline CRISP-ML(Q): auditoría, limpieza, CV 5-Fold, evaluación 20 % y exportación
│   └── build_static_site.py         # Compila `docs/` y exporta el modelo CatBoost exacto para GitHub Pages
├── artifacts/
│   ├── mushroom_catboost.cbm        # Modelo CatBoost entrenado y serializado (random_state=42)
│   ├── baseline_rf.joblib           # Modelo baseline Random Forest serializado
│   ├── report.json                  # Métricas reales, diccionario auditado, QA Q1–Q6 y casos verificados
│   └── plots/                       # 4 gráficos en alta resolución
├── app/
│   ├── main.py                      # Backend FastAPI + inferencia real (/api/predict) + QA en vivo (/api/qa-verify)
│   └── static/
│       ├── index.html               # Interfaz editorial botánica responsiva (móvil, tablet y escritorio)
│       ├── styles.css               # Paleta sólida editorial y escala tipográfica legible
│       ├── catboost-browser.js      # Evaluador exacto de los 1,000 árboles CatBoost en el navegador
│       └── app.js                   # Lógica dual (FastAPI / GitHub Pages), Chart.js interactivo y laboratorio
├── docs/                            # Sitio estático listo para GitHub Pages (inferencia CatBoost exacta en navegador)
├── Dockerfile                       # Contenedor Docker listo para producción (puerto 7860 / configurable con PORT)
├── render.yaml                      # Blueprint de despliegue en Render
├── Procfile                         # Compatible con Railway / Heroku
├── requirements.txt
└── run.py                           # Ejecución local en un comando
```

---

## Ejecución Local con Python

```powershell
# 1. Activar entorno virtual
.\.venv\Scripts\Activate.ps1

# 2. (Opcional) Re-ejecutar el pipeline completo CRISP-ML(Q) y regenerar docs/
python ml/train.py
python ml/build_static_site.py

# 3. Levantar FastAPI localmente
python run.py
```

Abrir en el navegador: **http://127.0.0.1:8000**

---

## Ejecución con Docker

```bash
# Construir imagen localmente
docker build -t te-mata-o-te-lo-comes:latest .

# Ejecutar contenedor en el puerto 8000
docker run -d --name te-mata-o-te-lo-comes -p 8000:7860 te-mata-o-te-lo-comes:latest
```

Luego abrir: **http://127.0.0.1:8000**

---

## Publicación en GitHub Pages (100 % en vivo sin servidor)

El proyecto incluye un motor exacto de inferencia CatBoost en JavaScript (`catboost-browser.js`) generado directamente desde `mushroom_catboost.cbm` mediante `python ml/build_static_site.py` (`diferencia máxima = 0.0000 %` respecto a Python):

1. En tu repositorio de GitHub entra a **Settings → Pages**.
2. En **Build and deployment → Source**, elige **Deploy from a branch**.
3. Selecciona la rama **`main`** y la carpeta **`/docs`**, y guarda.
4. En ~1 minuto quedará publicado en `https://ezequielitovelasquez.github.io/te-mata-o-te-lo-comes/`.

---

## Aviso Ético

Esta plataforma es una **herramienta académica de triaje preliminar** basada en datos históricos catalogados y **nunca sustituye la validación presencial de un micólogo certificado**.
