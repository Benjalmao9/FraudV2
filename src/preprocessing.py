"""
Carga y preprocesamiento del dataset unificado.

Decisiones (justificadas por la exploración inicial):
- Se eliminan columnas con fuga (auth_status), constantes (city) e IDs sintéticos.
- transaction_type llega con tipos mezclados (2 y "2") -> se fuerza a str.
- log_amount = log1p(amount): comprime la cola larga del monto.
- One-hot para categóricas de baja cardinalidad (XGBoost no acepta strings).
- `source` NO entra al modelo: se devuelve aparte para evaluar por fuente.
"""

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

import config


def load_data() -> pd.DataFrame:
    """Carga el CSV unificado forzando transaction_type a string (tipos mezclados)."""
    print(f"Cargando {config.DATA_PATH.name}...")
    df = pd.read_csv(config.DATA_PATH, dtype={"transaction_type": str})
    print(f"  Filas: {len(df):,} | Columnas: {len(df.columns)}")
    return df


def preprocess(df: pd.DataFrame):
    """
    Devuelve (X, y, source):
      X      -> features numéricas listas para XGBoost (float32)
      y      -> etiqueta is_fraud
      source -> fuente de cada fila (solo para análisis, no es feature)
    """
    print("\nPreprocesamiento:")

    y = df[config.TARGET_COLUMN].astype(np.int8)
    source = df[config.SOURCE_COLUMN].copy()

    X = df.drop(columns=config.DROP_COLUMNS
                + [config.TARGET_COLUMN, config.SOURCE_COLUMN])
    print(f"  Columnas eliminadas ({len(config.DROP_COLUMNS)}): "
          f"{', '.join(config.DROP_COLUMNS)}")

    # Feature derivada: el monto tiene cola larga (mediana 8, máx 25,691).
    X["log_amount"] = np.log1p(X["amount"])

    # One-hot de categóricas (baja cardinalidad tras unificar tipos).
    antes = X.shape[1]
    X = pd.get_dummies(X, columns=config.CATEGORICAL_COLUMNS, dtype=np.int8)
    print(f"  One-hot: {antes} -> {X.shape[1]} columnas "
          f"({', '.join(config.CATEGORICAL_COLUMNS)})")

    # float32: a 2.4M filas, reduce memoria a la mitad sin perder precisión útil.
    for col in X.select_dtypes(include="float64").columns:
        X[col] = X[col].astype(np.float32)

    print(f"  X final: {X.shape[0]:,} filas x {X.shape[1]} features")
    return X, y, source


def stratified_split(X, y, source):
    """Split estratificado 80/20 que también divide `source` (alineado por índice)."""
    X_train, X_test, y_train, y_test, src_train, src_test = train_test_split(
        X, y, source,
        test_size=config.TEST_SIZE,
        stratify=y,
        random_state=config.RANDOM_STATE,
    )
    print(f"\n  Train: {len(X_train):,} filas | Test: {len(X_test):,} filas")
    print(f"  % fraude -> train: {y_train.mean():.4%} | test: {y_test.mean():.4%}")
    return X_train, X_test, y_train, y_test, src_train, src_test
