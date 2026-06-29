"""
Unificación SIN pérdida de features (outer join + NaN nativo) — FraudV2.

Motivación: el unified_schema.csv redujo todas las fuentes al denominador
común y destruyó la señal (AUC-PR 0.499; ulb pasó de 0.82 a 0.003).
Aquí se unifican los *_clean.csv conservando TODAS las features nativas.

Tres técnicas para reducir los trade-offs del outer join:
  1) `source` como one-hot EXPLÍCITO -> el modelo enruta por fuente de forma
     limpia en vez de inferirla del patrón de NaN.
  2) Features "ancla" comparables entre fuentes (z-score del log-monto por
     fuente, monto redondo, monto alto vs p95 de su fuente) -> permiten
     patrones genuinamente cruzados.
  3) Las features con el mismo nombre pero distinto significado se prefijan
     por fuente (p.ej. sparkov.month vs baf.month) -> no se conflan; las
     genuinamente compatibles (V1-V28 de ulb y cc2023, amount, log_amount)
     SÍ se comparten.

XGBoost maneja NaN nativamente: en cada split aprende hacia qué rama enviar
los valores faltantes -> no se imputa nada.

SMOTE opcional (--smote): se aplica POR FUENTE, SOLO sobre el train y en el
espacio nativo de cada fuente (sin NaN), ANTES del outer join. El test jamás
se toca. cc2023 se omite (ya está 50/50).

Uso:  python unified_native.py            (sin SMOTE)
      python unified_native.py --smote    (con SMOTE ratio 0.1 por fuente)
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split

import config
from src.evaluation import (
    evaluate_model,
    plot_confusion_matrix,
    plot_precision_recall_curve,
)
from src.model import build_model, compute_scale_pos_weight, save_model, train_model

DOWNLOADS = Path(r"C:\Users\benja\Downloads")

USE_SMOTE = "--smote" in sys.argv
SMOTE_RATIO = 0.1  # fase 1: ratios mayores degradan precision sin ganar AUC-PR

# Features compartidas entre fuentes (mismo nombre = mismo significado).
# Todo lo demás se prefija con la fuente para evitar colisiones falsas.
SHARED = {"amount", "log_amount"} | {f"V{i}" for i in range(1, 29)}

SOURCES = {
    "ulb":     {"path": DOWNLOADS / "ulb_clean.csv",     "drop": ["source"]},
    "cc2023":  {"path": DOWNLOADS / "cc2023_clean.csv",  "drop": ["source", "id"]},
    "sparkov": {"path": DOWNLOADS / "sparkov_clean.csv", "drop": ["source"]},
    "paysim":  {"path": DOWNLOADS / "paysim_clean.csv",  "drop": ["source", "nameOrig", "nameDest"]},
    "baf":     {"path": DOWNLOADS / "baf_clean.csv",     "drop": ["source"]},
}
TARGET = "label"


def load_native(nombre: str) -> tuple[pd.DataFrame, pd.Series]:
    """Carga una fuente con sus features nativas (solo numéricas, float32)."""
    spec = SOURCES[nombre]
    df = pd.read_csv(spec["path"])
    df = df.drop(columns=[c for c in spec["drop"] if c in df.columns])
    y = df[TARGET].astype(np.int8)
    X = df.drop(columns=[TARGET])
    X = X.drop(columns=X.select_dtypes(exclude="number").columns.tolist())
    X = X.astype(np.float32)
    print(f"  {nombre}: {len(X):,} filas x {X.shape[1]} features nativas "
          f"| fraude {y.mean():.4%}")
    return X, y


def apply_smote(X_train, y_train, nombre: str):
    """SMOTE en el espacio nativo de la fuente (solo train). Omite cc2023."""
    from imblearn.over_sampling import SMOTE

    ratio_actual = y_train.mean() / (1 - y_train.mean())
    if ratio_actual >= SMOTE_RATIO:
        print(f"    SMOTE omitido en {nombre} (ratio actual {ratio_actual:.3f} "
              f">= objetivo {SMOTE_RATIO})")
        return X_train, y_train
    sm = SMOTE(sampling_strategy=SMOTE_RATIO, random_state=config.RANDOM_STATE)
    X_res, y_res = sm.fit_resample(X_train, y_train)
    print(f"    SMOTE {nombre}: {len(X_train):,} -> {len(X_res):,} filas "
          f"(positivos {int(y_train.sum()):,} -> {int(y_res.sum()):,})")
    return X_res.astype(np.float32), y_res.astype(np.int8)


def add_anchor_features(X_train, X_test):
    """
    Features ancla comparables entre fuentes. Las estadísticas (media, std,
    p95) se calculan SOLO sobre el train de la fuente -> sin fuga al test.
    """
    mu = float(X_train["log_amount"].mean())
    sd = float(X_train["log_amount"].std()) or 1.0
    p95 = float(X_train["log_amount"].quantile(0.95))
    for X in (X_train, X_test):
        X["amount_zscore"] = ((X["log_amount"] - mu) / sd).astype(np.float32)
        X["is_high_amount"] = (X["log_amount"] > p95).astype(np.int8)
        if "amount" in X.columns:
            X["is_round_amount"] = (X["amount"] % 1 == 0).astype(np.int8)
    return X_train, X_test


def prefix_specific(X: pd.DataFrame, nombre: str) -> pd.DataFrame:
    """Prefija las columnas específicas de la fuente (las SHARED se comparten)."""
    anchors = {"amount_zscore", "is_high_amount", "is_round_amount"}
    renombres = {c: f"{nombre}__{c}" for c in X.columns
                 if c not in SHARED and c not in anchors}
    return X.rename(columns=renombres)


def evaluate_by_source(model, X_test, y_test, src_test, threshold, out_dir):
    y_proba = model.predict_proba(X_test)[:, 1]
    y_pred = (y_proba >= threshold).astype(int)
    filas = []
    for fuente in sorted(src_test.unique()):
        mask = (src_test == fuente).to_numpy()
        yt, yp, pr = y_test[mask], y_pred[mask], y_proba[mask]
        filas.append({
            "fuente": fuente,
            "filas_test": int(mask.sum()),
            "precision": round(precision_score(yt, yp, zero_division=0), 4),
            "recall": round(recall_score(yt, yp, zero_division=0), 4),
            "f1": round(f1_score(yt, yp, zero_division=0), 4),
            "auc_pr": round(average_precision_score(yt, pr), 4),
        })
    tabla = pd.DataFrame(filas)
    print("\n  Desempeño por fuente (test):")
    print(tabla.to_string(index=False))
    tabla.to_csv(out_dir / "metricas_por_fuente.csv", index=False)
    return tabla


def build_unified(use_smote: bool = False):
    """
    Ensambla el dataset unificado sin pérdida (reutilizable por otros scripts).
    Devuelve (X_train, X_test, y_train, y_test, src_train, src_test).
    """
    trains_X, trains_y, trains_src = [], [], []
    tests_X, tests_y, tests_src = [], [], []

    for nombre in SOURCES:
        print(f"\nFuente {nombre}:")
        X, y = load_native(nombre)

        # Split POR FUENTE (test intacto antes de cualquier aumento).
        X_tr, X_te, y_tr, y_te = train_test_split(
            X, y, test_size=config.TEST_SIZE, stratify=y,
            random_state=config.RANDOM_STATE,
        )
        del X, y

        if use_smote:
            X_tr, y_tr = apply_smote(X_tr, y_tr, nombre)

        X_tr, X_te = add_anchor_features(X_tr.copy(), X_te.copy())
        X_tr = prefix_specific(X_tr, nombre)
        X_te = prefix_specific(X_te, nombre)

        trains_X.append(X_tr); trains_y.append(y_tr)
        trains_src.append(pd.Series(nombre, index=range(len(X_tr))))
        tests_X.append(X_te); tests_y.append(y_te)
        tests_src.append(pd.Series(nombre, index=range(len(X_te))))

    # ---- outer join: unión de columnas, NaN donde la fuente no la tiene --
    print("\nUnificando (outer join)...")
    X_train = pd.concat(trains_X, axis=0, ignore_index=True, sort=False)
    X_test = pd.concat(tests_X, axis=0, ignore_index=True, sort=False)
    y_train = pd.concat(trains_y, ignore_index=True)
    y_test = pd.concat(tests_y, ignore_index=True)
    src_train = pd.concat(trains_src, ignore_index=True)
    src_test = pd.concat(tests_src, ignore_index=True)
    del trains_X, tests_X

    # Técnica 1: la fuente como one-hot explícito (routing limpio).
    for nombre in SOURCES:
        X_train[f"src_{nombre}"] = (src_train == nombre).astype(np.int8)
        X_test[f"src_{nombre}"] = (src_test == nombre).astype(np.int8)
    X_test = X_test[X_train.columns]  # mismo orden de columnas

    nan_pct = 100 * X_train.isna().to_numpy().mean()
    print(f"  Train: {len(X_train):,} filas x {X_train.shape[1]} features "
          f"| {nan_pct:.1f}% NaN")
    print(f"  Test:  {len(X_test):,} filas | fraude test: {y_test.mean():.4%}")
    return X_train, X_test, y_train, y_test, src_train, src_test


def main():
    variante = "con_smote" if USE_SMOTE else "sin_smote"
    out_dir = config.RESULTS_DIR / "unified_native" / variante
    out_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 70)
    print(f"FRAUDV2 — UNIFICACIÓN SIN PÉRDIDA (outer join, NaN nativo) [{variante}]")
    print("=" * 70)

    X_train, X_test, y_train, y_test, src_train, src_test = build_unified(USE_SMOTE)

    # ---- entrenamiento ----------------------------------------------------
    print("\nEntrenamiento:")
    spw = compute_scale_pos_weight(y_train)
    model = build_model(config.XGB_PARAMS, scale_pos_weight=spw)
    model = train_model(model, X_train, y_train)

    # ---- evaluación -------------------------------------------------------
    print("\nEvaluación global (test):")
    evaluate_model(model, X_test, y_test, threshold=config.DECISION_THRESHOLD,
                   label=f"unified_native_{variante}", output_dir=out_dir)
    evaluate_by_source(model, X_test, y_test, src_test,
                       config.DECISION_THRESHOLD, out_dir)

    plot_confusion_matrix(model, X_test, y_test, config.DECISION_THRESHOLD,
                          out_dir / "matriz_confusion.png",
                          title=f"Unificado nativo ({variante})")
    plot_precision_recall_curve(model, X_test, y_test,
                                out_dir / "curva_pr.png",
                                label=f"Unificado nativo ({variante})")
    save_model(model, out_dir, name=f"modelo_unified_native_{variante}")
    with open(out_dir / "columnas.json", "w", encoding="utf-8") as f:
        json.dump(list(X_train.columns), f, indent=2, ensure_ascii=False)

    print(f"\nUnificación nativa [{variante}] completada.")


if __name__ == "__main__":
    main()
