"""
Optuna con OBJETIVO DIRECTO de precisión — FraudV2 (técnica #4).

Diferencia clave vs tune_optuna.py: la métrica objetivo deja de ser AUC-PR
(proxy global de la curva completa) y pasa a ser exactamente lo que pide el
proyecto:

    maximizar  precision  sujeto a  recall >= 0.95

Para cada trial y cada fold de validación se calcula la curva precision-recall
y se toma la máxima precision alcanzable con recall >= RECALL_FLOOR. Si el
trial no alcanza el piso de recall a ningún umbral, devuelve 0 (descartado).

Al final, el mejor trial se re-entrena sobre el train completo; el umbral
operativo que cumple el piso se elige en una validación interna (no en test)
y se reporta una sola vez sobre test.

A batir: precision 0.928 @ recall 0.974 (Optuna AUC-PR, umbral 0.5).

Uso:  python tune_optuna_precision.py
"""

import json
import time

import numpy as np
import optuna
from sklearn.metrics import precision_recall_curve, precision_score, recall_score
from sklearn.model_selection import StratifiedKFold, train_test_split
from xgboost import XGBClassifier

import config
from src.evaluation import evaluate_model
from src.model import build_model, compute_scale_pos_weight, save_model, train_model
from unified_native import build_unified, evaluate_by_source

SAMPLE_ROWS = 600_000
N_TRIALS = 50
CV_FOLDS = 3
RECALL_FLOOR = 0.95

OUT_DIR = config.RESULTS_DIR / "unified_native" / "optuna_precision"


def precision_at_recall(y_true, proba, floor: float) -> tuple[float, float]:
    """Máxima precision alcanzable con recall >= floor y su umbral."""
    prec, rec, thr = precision_recall_curve(y_true, proba)
    # prec/rec tienen un punto extra al final (recall=0); thr alinea con [:-1].
    validos = np.where(rec[:-1] >= floor)[0]
    if len(validos) == 0:
        return 0.0, 0.5
    idx = validos[np.argmax(prec[validos])]
    return float(prec[idx]), float(thr[idx])


def main():
    print("=" * 70)
    print(f"FRAUDV2 — OPTUNA OBJETIVO DIRECTO: precision @ recall>={RECALL_FLOOR}")
    print("=" * 70)
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    X_train, X_test, y_train, y_test, src_train, src_test = build_unified(False)
    spw = compute_scale_pos_weight(y_train)

    X_search, _, y_search, _ = train_test_split(
        X_train, y_train, train_size=SAMPLE_ROWS / len(X_train),
        stratify=y_train, random_state=config.RANDOM_STATE,
    )
    X_search = X_search.reset_index(drop=True)
    y_search = y_search.reset_index(drop=True)
    print(f"\n  Muestra para búsqueda: {len(X_search):,} filas "
          f"| fraude {y_search.mean():.4%}")

    folds = list(StratifiedKFold(n_splits=CV_FOLDS, shuffle=True,
                                 random_state=config.RANDOM_STATE)
                 .split(X_search, y_search))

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
            p_at_r, _ = precision_at_recall(y_search.iloc[idx_va], proba,
                                            RECALL_FLOOR)
            scores.append(p_at_r)
            trial.report(float(np.mean(scores)), step=i)
            if trial.should_prune():
                raise optuna.TrialPruned()
        return float(np.mean(scores))

    study = optuna.create_study(
        direction="maximize",
        sampler=optuna.samplers.TPESampler(seed=config.RANDOM_STATE),
        pruner=optuna.pruners.MedianPruner(n_startup_trials=8, n_warmup_steps=1),
        study_name="unified_native_precision_at_recall",
    )
    print(f"\n  Optimizando: {N_TRIALS} trials (objetivo: precision @ "
          f"recall>={RECALL_FLOOR})...")
    t0 = time.time()
    study.optimize(objective, n_trials=N_TRIALS, show_progress_bar=False)
    mins = (time.time() - t0) / 60
    podados = sum(t.state == optuna.trial.TrialState.PRUNED for t in study.trials)
    print(f"  Completado en {mins:.1f} min ({podados} podados de {N_TRIALS})")
    print(f"  Mejor precision@recall>={RECALL_FLOOR} (CV): {study.best_value:.4f}")
    print(f"  Mejores params: {study.best_params}")
    del X_search, y_search

    params_best = {**config.XGB_PARAMS, **study.best_params}

    # ---- umbral operativo en validación interna (no test) ----------------
    print("\n  Eligiendo umbral operativo en validación interna...")
    X_fit, X_val, y_fit, y_val = train_test_split(
        X_train, y_train, test_size=0.25,
        stratify=y_train, random_state=config.RANDOM_STATE,
    )
    spw_fit = compute_scale_pos_weight(y_fit)
    modelo_val = build_model(params_best, scale_pos_weight=spw_fit)
    modelo_val = train_model(modelo_val, X_fit, y_fit)
    proba_val = modelo_val.predict_proba(X_val)[:, 1]
    p_val, t_oper = precision_at_recall(y_val, proba_val, RECALL_FLOOR)
    print(f"  t_oper = {t_oper:.4f} -> precision(val) {p_val:.4f} "
          f"@ recall>={RECALL_FLOOR}")
    del X_fit, y_fit, X_val, y_val, proba_val, modelo_val

    # ---- modelo final en train completo + evaluación única en test -------
    print("\n  Re-entrenando sobre el train completo...")
    modelo = build_model(params_best, scale_pos_weight=spw)
    modelo = train_model(modelo, X_train, y_train)

    print("\nEvaluación final en TEST:")
    print(f"\n--- umbral operativo t={t_oper:.4f} ---")
    m_oper = evaluate_model(modelo, X_test, y_test, threshold=t_oper,
                            label=f"optunaP_t_{t_oper:.4f}", output_dir=OUT_DIR)
    print("\n--- umbral 0.5 (referencia) ---")
    m_05 = evaluate_model(modelo, X_test, y_test, threshold=0.5,
                          label="optunaP_t_0.50", output_dir=OUT_DIR)
    print(f"\nPor fuente (umbral operativo {t_oper:.4f}):")
    evaluate_by_source(modelo, X_test, y_test, src_test, t_oper, OUT_DIR)
    save_model(modelo, OUT_DIR, name="modelo_optuna_precision")

    with open(OUT_DIR / "resumen.json", "w", encoding="utf-8") as f:
        json.dump({
            "objetivo": f"max precision sujeto a recall >= {RECALL_FLOOR}",
            "mejor_cv": round(study.best_value, 5),
            "mejores_params": study.best_params,
            "t_operativo": round(t_oper, 4),
            "minutos": round(mins, 1),
            "trials_podados": podados,
            "test_umbral_oper": {k: m_oper[k] for k in
                                 ("precision_fraude", "recall_fraude",
                                  "f1_fraude", "auc_pr")},
            "test_umbral_05": {k: m_05[k] for k in
                               ("precision_fraude", "recall_fraude",
                                "f1_fraude", "auc_pr")},
        }, f, indent=2, ensure_ascii=False)
    print(f"\n  [json] {OUT_DIR / 'resumen.json'}")
    print("\nOptuna con objetivo de precisión completado.")


if __name__ == "__main__":
    main()
