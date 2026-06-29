"""
Optimización bayesiana con Optuna (50 trials) — unificado nativo, FraudV2.

Diferencias vs RandomizedSearchCV (tune_unified_native.py):
- TPE (Tree-structured Parzen Estimator): cada trial se muestrea a partir de
  la densidad de los trials BUENOS anteriores -> explora con memoria, no a ciegas.
- MedianPruner: si a mitad de la validación cruzada un trial va peor que la
  mediana de los anteriores, se aborta -> se ahorra ~30-40% de cómputo.
- Espacio ampliado (n_estimators hasta 1000, reg_lambda hasta 10).

Métrica objetivo: AUC-PR (average_precision) promedio en 3-fold CV sobre una
muestra estratificada de 600K filas. El mejor trial se re-entrena sobre el
train completo (4.1M) y se evalúa UNA vez en test.

A batir (RandomizedSearch, 15 iter): precision 0.9105 | AUC-PR 0.9915 (test).

Uso:  python tune_optuna.py
"""

import json
import time

import numpy as np
import optuna
from sklearn.metrics import average_precision_score
from sklearn.model_selection import StratifiedKFold, train_test_split
from xgboost import XGBClassifier

import config
from src.evaluation import evaluate_model, plot_confusion_matrix
from src.model import build_model, compute_scale_pos_weight, save_model, train_model
from unified_native import build_unified, evaluate_by_source

SAMPLE_ROWS = 600_000
N_TRIALS = 50
CV_FOLDS = 3

OUT_DIR = config.RESULTS_DIR / "unified_native" / "optuna"


def main():
    print("=" * 70)
    print(f"FRAUDV2 — OPTUNA ({N_TRIALS} trials, TPE + MedianPruner)")
    print("=" * 70)

    OUT_DIR.mkdir(parents=True, exist_ok=True)

    X_train, X_test, y_train, y_test, src_train, src_test = build_unified(False)
    spw = compute_scale_pos_weight(y_train)

    # Muestra estratificada para la búsqueda (mismo tamaño que RandomizedSearch
    # para que la comparación TPE vs aleatorio sea justa).
    X_search, _, y_search, _ = train_test_split(
        X_train, y_train, train_size=SAMPLE_ROWS / len(X_train),
        stratify=y_train, random_state=config.RANDOM_STATE,
    )
    X_search = X_search.reset_index(drop=True)
    y_search = y_search.reset_index(drop=True)
    print(f"\n  Muestra para búsqueda: {len(X_search):,} filas "
          f"| fraude {y_search.mean():.4%}")

    cv = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True,
                         random_state=config.RANDOM_STATE)
    folds = list(cv.split(X_search, y_search))

    def objective(trial: optuna.Trial) -> float:
        params = {
            "max_depth": trial.suggest_int("max_depth", 3, 10),
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
            "n_estimators": trial.suggest_int("n_estimators", 200, 1000),
            "subsample": trial.suggest_float("subsample", 0.6, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.6, 1.0),
            "min_child_weight": trial.suggest_int("min_child_weight", 1, 10),
            "gamma": trial.suggest_float("gamma", 0.0, 1.0),
            "reg_alpha": trial.suggest_float("reg_alpha", 1e-3, 1.0, log=True),
            "reg_lambda": trial.suggest_float("reg_lambda", 0.1, 10.0, log=True),
        }
        scores = []
        for i, (idx_tr, idx_va) in enumerate(folds):
            model = XGBClassifier(
                **params, tree_method="hist", eval_metric="aucpr",
                n_jobs=-1, random_state=config.RANDOM_STATE,
                scale_pos_weight=spw,
            )
            model.fit(X_search.iloc[idx_tr], y_search.iloc[idx_tr])
            proba = model.predict_proba(X_search.iloc[idx_va])[:, 1]
            scores.append(average_precision_score(y_search.iloc[idx_va], proba))

            # Pruning: si el promedio parcial va peor que la mediana de los
            # trials previos en este mismo punto, abortar el trial.
            trial.report(float(np.mean(scores)), step=i)
            if trial.should_prune():
                raise optuna.TrialPruned()
        return float(np.mean(scores))

    sampler = optuna.samplers.TPESampler(seed=config.RANDOM_STATE)
    pruner = optuna.pruners.MedianPruner(n_startup_trials=8, n_warmup_steps=1)
    study = optuna.create_study(direction="maximize", sampler=sampler,
                                pruner=pruner, study_name="unified_native_aucpr")

    print(f"\n  Optimizando: {N_TRIALS} trials x (hasta) {CV_FOLDS} folds...")
    t0 = time.time()
    study.optimize(objective, n_trials=N_TRIALS, show_progress_bar=False)
    mins = (time.time() - t0) / 60
    podados = sum(t.state == optuna.trial.TrialState.PRUNED for t in study.trials)
    print(f"  Optimización completada en {mins:.1f} min "
          f"({podados} trials podados de {N_TRIALS})")
    print(f"  Mejor AUC-PR (CV): {study.best_value:.4f}")
    print(f"  Mejores params: {study.best_params}")
    del X_search, y_search

    # ---- refit del mejor trial sobre el train completo -------------------
    print("\n  Re-entrenando mejor configuración sobre el train completo...")
    params_best = {**config.XGB_PARAMS, **study.best_params}
    modelo = build_model(params_best, scale_pos_weight=spw)
    modelo = train_model(modelo, X_train, y_train)

    # ---- evaluación final -------------------------------------------------
    print("\nEvaluación final en TEST (umbral 0.5):")
    m = evaluate_model(modelo, X_test, y_test, threshold=0.5,
                       label="optuna_umbral_0.50", output_dir=OUT_DIR)
    print("\nPor fuente:")
    evaluate_by_source(modelo, X_test, y_test, src_test, 0.5, OUT_DIR)
    plot_confusion_matrix(modelo, X_test, y_test, 0.5,
                          OUT_DIR / "matriz_confusion_optuna.png",
                          title="Unificado nativo (Optuna)")
    save_model(modelo, OUT_DIR, name="modelo_unified_native_optuna")

    # Historial completo de trials (para la figura de convergencia del reporte).
    historial = [{"trial": t.number,
                  "estado": t.state.name,
                  "auc_pr_cv": (round(t.value, 5) if t.value is not None else None),
                  "params": t.params}
                 for t in study.trials]
    with open(OUT_DIR / "historial_trials.json", "w", encoding="utf-8") as f:
        json.dump({
            "mejor_auc_pr_cv": round(study.best_value, 5),
            "mejores_params": study.best_params,
            "minutos": round(mins, 1),
            "trials_podados": podados,
            "test": {k: m[k] for k in ("precision_fraude", "recall_fraude",
                                       "f1_fraude", "auc_pr")},
            "historial": historial,
        }, f, indent=2, ensure_ascii=False)
    print(f"\n  [json] {OUT_DIR / 'historial_trials.json'}")
    print("\nOptimización con Optuna completada.")


if __name__ == "__main__":
    main()
