"""
Tuning + selección de umbral para el unificado nativo — FraudV2.

Objetivo: aumentar la PRECISIÓN del modelo unificado sin pérdida
(unified_native sin SMOTE: precision 0.896 / AUC-PR 0.991 @ umbral 0.5).

Dos palancas en secuencia (ambas validadas en fases anteriores):
  1) TUNING: RandomizedSearchCV con reg_alpha/reg_lambda sobre una muestra
     estratificada del train; la mejor config se re-entrena en el train
     completo y se evalúa una sola vez en test.
  2) UMBRAL: con los params ganadores, se entrena en el 75% del train y se
     barre el umbral en el 25% de validación (regla: máx precision con
     recall >= recall@0.5). El t* elegido se aplica al modelo final en test.

Uso:  python tune_unified_native.py
"""

import json
import time

import matplotlib
import numpy as np
from scipy.stats import loguniform, randint, uniform
from sklearn.metrics import precision_score, recall_score
from sklearn.model_selection import (
    RandomizedSearchCV,
    StratifiedKFold,
    train_test_split,
)
from xgboost import XGBClassifier

matplotlib.use("Agg")
import matplotlib.pyplot as plt

import config
from src.evaluation import evaluate_model, plot_confusion_matrix
from src.model import build_model, compute_scale_pos_weight, save_model, train_model
from unified_native import build_unified, evaluate_by_source

SAMPLE_ROWS = 600_000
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
    "reg_alpha": loguniform(1e-3, 1.0),
    "reg_lambda": loguniform(0.1, 5.0),
}


def main():
    print("=" * 70)
    print("FRAUDV2 — TUNING + UMBRAL DEL UNIFICADO NATIVO")
    print("=" * 70)

    out_dir = config.RESULTS_DIR / "unified_native" / "tuned"
    out_dir.mkdir(parents=True, exist_ok=True)

    X_train, X_test, y_train, y_test, src_train, src_test = build_unified(False)
    spw = compute_scale_pos_weight(y_train)

    # ================= 1) BÚSQUEDA =======================================
    frac = SAMPLE_ROWS / len(X_train)
    X_search, _, y_search, _ = train_test_split(
        X_train, y_train, train_size=frac,
        stratify=y_train, random_state=config.RANDOM_STATE,
    )
    print(f"\n  Muestra para búsqueda: {len(X_search):,} filas ({frac:.0%}) "
          f"| fraude {y_search.mean():.4%}")

    base = XGBClassifier(
        tree_method="hist", eval_metric="aucpr", n_jobs=-1,
        random_state=config.RANDOM_STATE, scale_pos_weight=spw,
    )
    search = RandomizedSearchCV(
        base, ESPACIO, n_iter=N_ITER, scoring="average_precision",
        cv=StratifiedKFold(n_splits=CV_FOLDS, shuffle=True,
                           random_state=config.RANDOM_STATE),
        verbose=1, n_jobs=1, random_state=config.RANDOM_STATE, refit=False,
    )
    print(f"  Buscando: {N_ITER} iter x {CV_FOLDS} folds...")
    t0 = time.time()
    search.fit(X_search, y_search)
    print(f"  Búsqueda completada en {(time.time() - t0) / 60:.1f} min "
          f"| mejor AUC-PR (CV): {search.best_score_:.4f}")
    print(f"  Mejores params: {search.best_params_}")
    del X_search, y_search

    params_tuned = {**config.XGB_PARAMS, **search.best_params_}
    params_tuned["n_estimators"] = int(params_tuned["n_estimators"])
    params_tuned["max_depth"] = int(params_tuned["max_depth"])

    # ================= 2) UMBRAL (validación interna) ====================
    print("\n  Selección de umbral: train-fit 75% / validación 25%...")
    X_fit, X_val, y_fit, y_val = train_test_split(
        X_train, y_train, test_size=0.25,
        stratify=y_train, random_state=config.RANDOM_STATE,
    )
    spw_fit = compute_scale_pos_weight(y_fit)
    modelo_val = build_model(params_tuned, scale_pos_weight=spw_fit)
    modelo_val = train_model(modelo_val, X_fit, y_fit)
    del X_fit, y_fit

    proba_val = modelo_val.predict_proba(X_val)[:, 1]
    thresholds = np.arange(0.01, 1.0, 0.01)
    precs, recs = [], []
    for t in thresholds:
        y_pred = (proba_val >= t).astype(int)
        precs.append(precision_score(y_val, y_pred, zero_division=0))
        recs.append(recall_score(y_val, y_pred))
    precs, recs = np.array(precs), np.array(recs)

    recall_ref = recs[np.argmin(np.abs(thresholds - 0.5))]
    candidatos = np.where(recs >= recall_ref)[0]
    idx_star = candidatos[np.argmax(precs[candidatos])]
    t_star = float(thresholds[idx_star])
    print(f"  Recall ref (0.5, val): {recall_ref:.4f}")
    print(f"  t* = {t_star:.2f} -> precision(val) {precs[idx_star]:.4f} "
          f"| recall(val) {recs[idx_star]:.4f}")
    del X_val, y_val, modelo_val

    fig, ax = plt.subplots(figsize=(7, 5))
    ax.plot(thresholds, precs, label="Precision (validación)", lw=2)
    ax.plot(thresholds, recs, label="Recall (validación)", lw=2)
    ax.axvline(t_star, ls="--", color="red", label=f"t* = {t_star:.2f}")
    ax.set_xlabel("Umbral"); ax.set_ylabel("Métrica")
    ax.set_title("Barrido de umbral — unificado nativo (tuned)")
    ax.legend(); ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_dir / "barrido_umbral.png", dpi=120)
    plt.close(fig)

    # ================= 3) MODELO FINAL (train completo) ==================
    print("\n  Re-entrenando mejor config sobre el train completo...")
    modelo = build_model(params_tuned, scale_pos_weight=spw)
    modelo = train_model(modelo, X_train, y_train)

    print("\nEvaluación final en TEST:")
    print("\n--- umbral 0.5 ---")
    m_05 = evaluate_model(modelo, X_test, y_test, threshold=0.5,
                          label="tuned_umbral_0.50", output_dir=out_dir)
    print(f"\n--- umbral t*={t_star:.2f} ---")
    m_ts = evaluate_model(modelo, X_test, y_test, threshold=t_star,
                          label=f"tuned_umbral_{t_star:.2f}", output_dir=out_dir)

    print(f"\nPor fuente (umbral t*={t_star:.2f}):")
    evaluate_by_source(modelo, X_test, y_test, src_test, t_star, out_dir)

    plot_confusion_matrix(modelo, X_test, y_test, t_star,
                          out_dir / "matriz_confusion_tstar.png",
                          title="Unificado nativo tuned (alta precisión)")
    save_model(modelo, out_dir, name="modelo_unified_native_tuned")

    resumen = {
        "mejores_params": {k: (round(v, 5) if isinstance(v, float) else int(v))
                           for k, v in search.best_params_.items()},
        "mejor_auc_pr_cv": round(search.best_score_, 4),
        "t_star": t_star,
        "test_umbral_05": {k: m_05[k] for k in
                           ("precision_fraude", "recall_fraude", "f1_fraude", "auc_pr")},
        "test_umbral_tstar": {k: m_ts[k] for k in
                              ("precision_fraude", "recall_fraude", "f1_fraude", "auc_pr")},
    }
    with open(out_dir / "resumen_tuning.json", "w", encoding="utf-8") as f:
        json.dump(resumen, f, indent=2, ensure_ascii=False)
    print(f"\n  [json] {out_dir / 'resumen_tuning.json'}")
    print("\nTuning del unificado nativo completado.")


if __name__ == "__main__":
    main()
