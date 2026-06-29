"""
Configuración central — FraudV2 (dataset unificado multi-fuente).

Todas las decisiones de columnas vienen de la exploración inicial
(explorar_datos.py); ver comentarios de cada bloque.
"""

from pathlib import Path

# ---------------------------------------------------------------- rutas
BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = Path(r"C:\Users\benja\Downloads\unified_schema.csv")
RESULTS_DIR = BASE_DIR / "results"
FIGURES_DIR = RESULTS_DIR / "figures"
MODELS_DIR = RESULTS_DIR / "models"

# ---------------------------------------------------------------- datos
TARGET_COLUMN = "is_fraud"
SOURCE_COLUMN = "source"  # NO es feature: solo para evaluar por fuente

# Columnas eliminadas y el motivo (documentar en el reporte):
DROP_COLUMNS = [
    "auth_status",     # FUGA PERFECTA: FAILED=100% fraude, OK=0% -> codifica la etiqueta
    "city",            # constante ("UNKNOWN" en todas las filas)
    "transaction_id",  # único por fila (sin señal generalizable)
    "user_id",         # único por fila
    "account_id",      # único por fila
    "device_id",       # ~único por fila (relleno sintético)
    "ip_address",      # 256 valores ciclados sintéticos (10.x.x.x)
    "timestamp",       # 2.1M de 2.4M filas no parsean -> inutilizable
]

# Categóricas de baja cardinalidad -> one-hot:
CATEGORICAL_COLUMNS = ["transaction_type", "channel", "country"]

# ---------------------------------------------------------------- split
TEST_SIZE = 0.20
RANDOM_STATE = 42

# ---------------------------------------------------------------- modelo base
# Misma configuración de literatura validada en fase 1 (CPU, sin GPU).
XGB_PARAMS = {
    "max_depth": 6,
    "learning_rate": 0.1,
    "n_estimators": 300,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "tree_method": "hist",
    "eval_metric": "aucpr",
    "n_jobs": -1,
    "random_state": RANDOM_STATE,
}

# Umbral de decisión (se re-elegirá con validación en select_threshold.py).
DECISION_THRESHOLD = 0.5
