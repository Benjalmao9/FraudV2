"""
Pipeline base — FraudV2 (dataset unificado multi-fuente).

Pasos: cargar -> preprocesar -> split estratificado -> XGBoost base
       -> evaluación global Y por fuente -> persistir modelo.

Uso:  python main.py
"""

import json

import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
)

import config
from src.evaluation import (
    evaluate_model,
    plot_confusion_matrix,
    plot_precision_recall_curve,
)
from src.model import (
    build_model,
    compute_scale_pos_weight,
    save_model,
    train_model,
)
from src.preprocessing import load_data, preprocess, stratified_split


def evaluate_by_source(model, X_test, y_test, src_test, threshold: float) -> pd.DataFrame:
    """Métricas por fuente: el desbalance varía de 0.17% (ulb) a 50% (cc2023)."""
    y_proba = model.predict_proba(X_test)[:, 1]
    y_pred = (y_proba >= threshold).astype(int)

    filas = []
    for fuente in sorted(src_test.unique()):
        mask = (src_test == fuente).to_numpy()
        yt, yp, pr = y_test[mask], y_pred[mask], y_proba[mask]
        filas.append({
            "fuente": fuente,
            "filas_test": int(mask.sum()),
            "pct_fraude": round(100 * yt.mean(), 3),
            "precision": round(precision_score(yt, yp, zero_division=0), 4),
            "recall": round(recall_score(yt, yp, zero_division=0), 4),
            "f1": round(f1_score(yt, yp, zero_division=0), 4),
            "auc_pr": round(average_precision_score(yt, pr), 4),
        })
    tabla = pd.DataFrame(filas)
    print("\n  Desempeño por fuente (test):")
    print(tabla.to_string(index=False))
    return tabla


def main():
    print("=" * 70)
    print("FRAUDV2 — MODELO BASE SOBRE DATASET UNIFICADO")
    print("=" * 70)

    df = load_data()
    X, y, source = preprocess(df)
    del df  # liberar ~1.8 GB

    X_train, X_test, y_train, y_test, _, src_test = stratified_split(X, y, source)

    print("\nEntrenamiento:")
    spw = compute_scale_pos_weight(y_train)
    model = build_model(config.XGB_PARAMS, scale_pos_weight=spw)
    model = train_model(model, X_train, y_train)

    print("\nEvaluación global (test):")
    metricas = evaluate_model(model, X_test, y_test,
                              threshold=config.DECISION_THRESHOLD,
                              label="base_unificado",
                              output_dir=config.RESULTS_DIR)

    tabla_fuentes = evaluate_by_source(model, X_test, y_test, src_test,
                                       threshold=config.DECISION_THRESHOLD)
    ruta_fuentes = config.RESULTS_DIR / "metricas_por_fuente.csv"
    tabla_fuentes.to_csv(ruta_fuentes, index=False)
    print(f"  [tabla] {ruta_fuentes}")

    plot_confusion_matrix(model, X_test, y_test, config.DECISION_THRESHOLD,
                          config.FIGURES_DIR / "matriz_confusion_base.png",
                          title="Modelo base (unificado)")
    plot_precision_recall_curve(model, X_test, y_test,
                                config.FIGURES_DIR / "curva_pr_base.png",
                                label="XGBoost base")

    save_model(model, config.MODELS_DIR, name="modelo_base_unificado")
    with open(config.RESULTS_DIR / "features_usadas.json", "w", encoding="utf-8") as f:
        json.dump(list(X.columns), f, indent=2, ensure_ascii=False)

    print("\nPipeline base completado.")
    return metricas


if __name__ == "__main__":
    main()
