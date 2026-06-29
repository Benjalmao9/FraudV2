"""
Tuning por fuente con features NATIVAS — FraudV2.

Motivación (ver results/metricas_por_fuente.csv): el esquema unificado destruyó
la señal de cada dataset (ulb pasó de AUC-PR 0.82 a 0.003). Aquí se tunea cada
fuente por separado usando sus *_clean.csv con features originales.

Para cada fuente:
  1) Split estratificado 80/20.
  2) BASELINE: parámetros de literatura (los de fase 1) -> métrica de referencia.
  3) BÚSQUEDA: RandomizedSearchCV (muestra estratificada si el train es grande),
     espacio que incluye reg_alpha (L1) y reg_lambda (L2).
  4) Mejor config re-entrenada en el train completo -> evaluación en test.
  5) Tabla comparativa base vs tuned (la mejora de precisión es el foco).

Uso:  python tune_por_fuente.py
"""

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import loguniform, randint, uniform
from sklearn.model_selection import (
    RandomizedSearchCV,
    StratifiedKFold,
    train_test_split,
)
from xgboost import XGBClassifier

import config
from src.evaluation import evaluate_model
from src.model import build_model, compute_scale_pos_weight, save_model, train_model

DOWNLOADS = Path(r"C:\Users\benja\Downloads")
OUT_DIR = config.RESULTS_DIR / "por_fuente"

# Columnas a descartar por fuente (IDs, fugas conocidas y la marca de fuente).
DATASETS = {
    "ulb": {
        "path": DOWNLOADS / "ulb_clean.csv",
        "drop": ["source"],          # V1-V28 + time + amount, ya validado en fase 1
    },
    "cc2023": {
        "path": DOWNLOADS / "cc2023_clean.csv",
        "drop": ["source", "id"],    # id = fuga (corr 0.86 con la etiqueta, fase 1)
    },
    "sparkov": {
        "path": DOWNLOADS / "sparkov_clean.csv",
        "drop": ["source"],          # ya viene label-encoded (merchant, city, job...)
    },
    "paysim": {
        "path": DOWNLOADS / "paysim_clean.csv",
        "drop": ["source", "nameOrig", "nameDest"],  # IDs de cuenta (strings únicos)
    },
    "baf": {
        "path": DOWNLOADS / "baf_clean.csv",
        "drop": ["source"],          # 30 features comportamentales numéricas
    },
}

TARGET = "label"
SAMPLE_CAP = 400_000  # tope de filas para la búsqueda (el refit usa todo el train)
N_ITER = 15
CV_FOLDS = 3

ESPACIO = {
    "max_depth": randint(3, 9),
    "learning_rate": loguniform(0.01, 0.3),
    "n_estimators": randint(200, 800),
    "subsample": uniform(0.6, 0.4),
    "colsample_bytree": uniform(0.6, 0.4),
    "min_child_weight": randint(1, 11),
    "gamma": uniform(0.0, 1.0),
    "reg_alpha": loguniform(1e-3, 1.0),   # L1 — nuevo vs fase 1
    "reg_lambda": loguniform(0.1, 5.0),   # L2 — nuevo vs fase 1
}


def load_source(nombre: str, spec: dict):
    """Carga un *_clean.csv, descarta IDs/fugas y deja solo columnas numéricas."""
    print(f"\n  Cargando {spec['path'].name}...")
    df = pd.read_csv(spec["path"])
    df = df.drop(columns=[c for c in spec["drop"] if c in df.columns])

    y = df[TARGET].astype(np.int8)
    X = df.drop(columns=[TARGET])

    no_numericas = X.select_dtypes(exclude="number").columns.tolist()
    if no_numericas:
        print(f"  AVISO: descartando no numéricas: {no_numericas}")
        X = X.drop(columns=no_numericas)

    for col in X.select_dtypes(include="float64").columns:
        X[col] = X[col].astype(np.float32)

    print(f"  {nombre}: {len(X):,} filas x {X.shape[1]} features "
          f"| fraude: {y.mean():.4%}")
    return X, y


def tune_one(nombre: str, spec: dict) -> list[dict]:
    """Pipeline base-vs-tuned para una fuente. Devuelve filas para la tabla."""
    print("\n" + "=" * 70)
    print(f"FUENTE: {nombre.upper()}")
    print("=" * 70)

    X, y = load_source(nombre, spec)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=config.TEST_SIZE, stratify=y,
        random_state=config.RANDOM_STATE,
    )
    spw = compute_scale_pos_weight(y_train)
    out_fuente = OUT_DIR / nombre

    # ---- 2) baseline con parámetros de fase 1 ---------------------------
    print("\n  [1/3] Baseline (parámetros de literatura):")
    base = build_model(config.XGB_PARAMS, scale_pos_weight=spw)
    base = train_model(base, X_train, y_train)
    m_base = evaluate_model(base, X_test, y_test, label=f"{nombre}_base",
                            output_dir=out_fuente)

    # ---- 3) búsqueda sobre muestra (si hace falta) -----------------------
    if len(X_train) > SAMPLE_CAP:
        X_search, _, y_search, _ = train_test_split(
            X_train, y_train, train_size=SAMPLE_CAP / len(X_train),
            stratify=y_train, random_state=config.RANDOM_STATE,
        )
    else:
        X_search, y_search = X_train, y_train
    print(f"\n  [2/3] Búsqueda: {len(X_search):,} filas, {N_ITER} iter x "
          f"{CV_FOLDS} folds...")

    estimador = XGBClassifier(
        tree_method="hist", eval_metric="aucpr", n_jobs=-1,
        random_state=config.RANDOM_STATE, scale_pos_weight=spw,
    )
    search = RandomizedSearchCV(
        estimador, ESPACIO, n_iter=N_ITER, scoring="average_precision",
        cv=StratifiedKFold(n_splits=CV_FOLDS, shuffle=True,
                           random_state=config.RANDOM_STATE),
        verbose=1, n_jobs=1, random_state=config.RANDOM_STATE, refit=False,
    )
    t0 = time.time()
    search.fit(X_search, y_search)
    print(f"  Búsqueda terminada en {(time.time() - t0) / 60:.1f} min "
          f"| mejor AUC-PR (CV): {search.best_score_:.4f}")
    print(f"  Mejores params: {search.best_params_}")

    # ---- 4) refit en train completo + evaluación final -------------------
    print("\n  [3/3] Re-entrenando mejor config en el train completo:")
    params_tuned = {**config.XGB_PARAMS, **search.best_params_}
    params_tuned["n_estimators"] = int(params_tuned["n_estimators"])
    params_tuned["max_depth"] = int(params_tuned["max_depth"])
    tuned = build_model(params_tuned, scale_pos_weight=spw)
    tuned = train_model(tuned, X_train, y_train)
    m_tuned = evaluate_model(tuned, X_test, y_test, label=f"{nombre}_tuned",
                             output_dir=out_fuente)

    save_model(tuned, out_fuente, name=f"modelo_{nombre}_tuned")
    with open(out_fuente / "mejores_params.json", "w", encoding="utf-8") as f:
        json.dump({k: (round(v, 5) if isinstance(v, float) else int(v))
                   for k, v in search.best_params_.items()},
                  f, indent=2, ensure_ascii=False)

    fila_base = {"fuente": nombre, "modelo": "base", **{k: m_base[k] for k in
                 ("precision_fraude", "recall_fraude", "f1_fraude", "auc_pr")}}
    fila_tuned = {"fuente": nombre, "modelo": "tuned", **{k: m_tuned[k] for k in
                  ("precision_fraude", "recall_fraude", "f1_fraude", "auc_pr")}}
    return [fila_base, fila_tuned]


def main():
    print("=" * 70)
    print("FRAUDV2 — TUNING POR FUENTE (features nativas)")
    print("=" * 70)

    filas = []
    for nombre, spec in DATASETS.items():
        try:
            filas.extend(tune_one(nombre, spec))
        except Exception as e:  # una fuente fallida no debe tirar el resto
            print(f"\n  ERROR en {nombre}: {e}")
            filas.append({"fuente": nombre, "modelo": "ERROR", "precision_fraude": None,
                          "recall_fraude": None, "f1_fraude": None, "auc_pr": None})

        # tabla parcial tras cada fuente (por si se corta la ejecución)
        tabla = pd.DataFrame(filas)
        OUT_DIR.mkdir(parents=True, exist_ok=True)
        tabla.to_csv(OUT_DIR / "comparacion_tuning.csv", index=False)

    print("\n" + "=" * 70)
    print("TABLA FINAL: BASE vs TUNED POR FUENTE (test)")
    print("=" * 70)
    print(pd.DataFrame(filas).to_string(index=False))
    print(f"\n  [tabla] {OUT_DIR / 'comparacion_tuning.csv'}")
    print("\nTuning por fuente completado.")


if __name__ == "__main__":
    main()
