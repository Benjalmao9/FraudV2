"""
Optimización de hiperparámetros — FraudV2.

Foco solicitado: TUNING para mejorar la precisión. Novedades vs fase 1:
- Se añaden reg_alpha (L1) y reg_lambda (L2) al espacio de búsqueda
  (en fase 1 no se tunearon; ver tabla de hiperparámetros del reporte).
- scoring = AUC-PR (average_precision): el mejor proxy global del
  trade-off precision/recall bajo desbalance. La precisión final se
  ajusta después con el umbral (select_threshold.py).

Estrategia con 2.4M filas en CPU:
  1) La búsqueda corre sobre una MUESTRA estratificada del train
     (TUNE_SAMPLE_ROWS) para que sea computacionalmente viable.
  2) La mejor configuración se RE-ENTRENA sobre el train completo.
  3) Se evalúa una sola vez sobre el test intacto.

Uso:  python tune.py
"""

import json
import time

import numpy as np
from scipy.stats import loguniform, randint, uniform
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold, train_test_split
from xgboost import XGBClassifier

import config
from src.evaluation import evaluate_model, plot_confusion_matrix
from src.model import build_model, compute_scale_pos_weight, save_model, train_model
from src.preprocessing import load_data, preprocess, stratified_split

# Tamaño de la muestra estratificada usada SOLO para la búsqueda.
TUNE_SAMPLE_ROWS = 600_000
N_ITER = 20   # combinaciones aleatorias a probar
CV_FOLDS = 3  # StratifiedKFold


def main():
    print("=" * 70)
    print("FRAUDV2 — TUNING DE HIPERPARÁMETROS (RandomizedSearchCV)")
    print("=" * 70)

    df = load_data()
    X, y, source = preprocess(df)
    del df

    X_train, X_test, y_train, y_test, _, _ = stratified_split(X, y, source)
    spw = compute_scale_pos_weight(y_train)

    # ---- 1) Muestra estratificada del train para la búsqueda -------------
    frac = TUNE_SAMPLE_ROWS / len(X_train)
    X_search, _, y_search, _ = train_test_split(
        X_train, y_train,
        train_size=frac,
        stratify=y_train,
        random_state=config.RANDOM_STATE,
    )
    print(f"\n  Muestra para búsqueda: {len(X_search):,} filas "
          f"({frac:.0%} del train) | % fraude: {y_search.mean():.4%}")

    # ---- 2) Espacio de búsqueda (incluye regularización L1/L2) ----------
    espacio = {
        "max_depth": randint(3, 9),            # 3-8
        "learning_rate": loguniform(0.01, 0.3),
        "n_estimators": randint(200, 800),
        "subsample": uniform(0.6, 0.4),        # 0.6-1.0
        "colsample_bytree": uniform(0.6, 0.4), # 0.6-1.0
        "min_child_weight": randint(1, 11),    # 1-10
        "gamma": uniform(0.0, 1.0),
        "reg_alpha": loguniform(1e-3, 1.0),    # L1 (nuevo vs fase 1)
        "reg_lambda": loguniform(0.1, 5.0),    # L2 (nuevo vs fase 1)
    }

    base = XGBClassifier(
        tree_method="hist", eval_metric="aucpr", n_jobs=-1,
        random_state=config.RANDOM_STATE, scale_pos_weight=spw,
    )
    cv = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True,
                         random_state=config.RANDOM_STATE)
    search = RandomizedSearchCV(
        base, espacio,
        n_iter=N_ITER,
        scoring="average_precision",
        cv=cv,
        verbose=2,
        n_jobs=1,          # paralelismo dentro de XGBoost, no entre fits (RAM)
        random_state=config.RANDOM_STATE,
        refit=False,        # el refit lo hacemos a mano sobre el train COMPLETO
    )

    print(f"\n  Buscando: {N_ITER} combinaciones x {CV_FOLDS} folds "
          f"= {N_ITER * CV_FOLDS} entrenamientos...")
    t0 = time.time()
    search.fit(X_search, y_search)
    print(f"  Búsqueda completada en {(time.time() - t0) / 60:.1f} min")
    print(f"  Mejor AUC-PR (CV): {search.best_score_:.4f}")
    print(f"  Mejores parámetros: {search.best_params_}")

    # ---- 3) Re-entrenar la mejor config sobre el train completo ---------
    print("\n  Re-entrenando mejor configuración sobre el train completo...")
    mejores = {**config.XGB_PARAMS, **search.best_params_}
    mejores["n_estimators"] = int(mejores["n_estimators"])
    mejores["max_depth"] = int(mejores["max_depth"])
    modelo = build_model(mejores, scale_pos_weight=spw)
    modelo = train_model(modelo, X_train, y_train)

    # ---- 4) Evaluación final sobre test intacto -------------------------
    print("\nEvaluación del modelo optimizado (test):")
    out_dir = config.RESULTS_DIR / "tuned"
    evaluate_model(modelo, X_test, y_test, threshold=config.DECISION_THRESHOLD,
                   label="tuned_unificado", output_dir=out_dir)
    plot_confusion_matrix(modelo, X_test, y_test, config.DECISION_THRESHOLD,
                          out_dir / "matriz_confusion_tuned.png",
                          title="Modelo optimizado")
    save_model(modelo, out_dir, name="modelo_tuned_unificado")

    resumen = {
        "muestra_busqueda": len(X_search),
        "n_iter": N_ITER,
        "cv_folds": CV_FOLDS,
        "mejor_auc_pr_cv": round(search.best_score_, 4),
        "mejores_params": {k: (round(v, 5) if isinstance(v, float) else int(v))
                           for k, v in search.best_params_.items()},
    }
    with open(out_dir / "busqueda_resumen.json", "w", encoding="utf-8") as f:
        json.dump(resumen, f, indent=2, ensure_ascii=False)
    print(f"  [json] {out_dir / 'busqueda_resumen.json'}")

    print("\nTuning completado.")


if __name__ == "__main__":
    main()
