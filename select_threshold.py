"""
Selección rigurosa del umbral de decisión — FraudV2.

Misma metodología validada en fase 1:
  1) Del train se aparta un 25% como VALIDACIÓN (el test no se toca).
  2) Se entrena sobre el 75% restante.
  3) Se barre el umbral 0.01-0.99 en validación y se elige t* =
     máxima precision cuyo recall no caiga por debajo del recall@0.5.
  4) Se reporta UNA sola vez sobre el test con el modelo final.

Uso:  python select_threshold.py [ruta_modelo.joblib]
      (sin argumento entrena desde cero el modelo base)
"""

import json
import sys

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import precision_score, recall_score
from sklearn.model_selection import train_test_split

import config
from src.evaluation import evaluate_model, plot_confusion_matrix
from src.model import build_model, compute_scale_pos_weight, train_model
from src.preprocessing import load_data, preprocess, stratified_split


def sweep(y_true, y_proba, thresholds):
    """Precision y recall de la clase fraude para cada umbral."""
    precs, recs = [], []
    for t in thresholds:
        y_pred = (y_proba >= t).astype(int)
        precs.append(precision_score(y_true, y_pred, zero_division=0))
        recs.append(recall_score(y_true, y_pred, zero_division=0))
    return np.array(precs), np.array(recs)


def main():
    print("=" * 70)
    print("FRAUDV2 — SELECCIÓN DE UMBRAL (perfil alta precisión)")
    print("=" * 70)

    df = load_data()
    X, y, source = preprocess(df)
    del df
    X_train, X_test, y_train, y_test, _, _ = stratified_split(X, y, source)

    # ---- modelo: cargar si se pasó ruta, si no entrenar sobre 75% -------
    ruta_modelo = sys.argv[1] if len(sys.argv) > 1 else None

    # Partición interna train-fit / validación (la validación elige t*).
    X_fit, X_val, y_fit, y_val = train_test_split(
        X_train, y_train, test_size=0.25,
        stratify=y_train, random_state=config.RANDOM_STATE,
    )
    print(f"\n  Train-fit: {len(X_fit):,} | Validación: {len(X_val):,}")

    if ruta_modelo:
        print(f"  Cargando modelo: {ruta_modelo}")
        modelo_val = joblib.load(ruta_modelo)
        # OJO: si el modelo se entrenó con todo el train, la validación está
        # contaminada; este camino solo es válido para modelos ajenos al train.
    else:
        spw = compute_scale_pos_weight(y_fit)
        modelo_val = build_model(config.XGB_PARAMS, scale_pos_weight=spw)
        modelo_val = train_model(modelo_val, X_fit, y_fit)

    # ---- barrido en validación ------------------------------------------
    proba_val = modelo_val.predict_proba(X_val)[:, 1]
    thresholds = np.arange(0.01, 1.0, 0.01)
    precs, recs = sweep(y_val, proba_val, thresholds)

    recall_ref = recs[np.argmin(np.abs(thresholds - 0.5))]
    candidatos = np.where(recs >= recall_ref)[0]
    idx_estrella = candidatos[np.argmax(precs[candidatos])]
    t_estrella = float(thresholds[idx_estrella])
    print(f"\n  Recall de referencia (umbral 0.5, validación): {recall_ref:.4f}")
    print(f"  t* = {t_estrella:.2f} -> precision(val) {precs[idx_estrella]:.4f} "
          f"| recall(val) {recs[idx_estrella]:.4f}")

    # ---- figura del barrido ----------------------------------------------
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.plot(thresholds, precs, label="Precision (validación)", lw=2)
    ax.plot(thresholds, recs, label="Recall (validación)", lw=2)
    ax.axvline(t_estrella, ls="--", color="red", label=f"t* = {t_estrella:.2f}")
    ax.set_xlabel("Umbral de decisión")
    ax.set_ylabel("Métrica")
    ax.set_title("Barrido de umbral en validación")
    ax.legend()
    ax.grid(alpha=0.3)
    out_dir = config.RESULTS_DIR / "umbral"
    out_dir.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out_dir / "barrido_umbral.png", dpi=120)
    plt.close(fig)
    print(f"  [figura] {out_dir / 'barrido_umbral.png'}")

    # ---- evaluación final en test (una sola vez) -------------------------
    print("\nEvaluación final en TEST con t*:")
    evaluate_model(modelo_val, X_test, y_test, threshold=t_estrella,
                   label=f"umbral_{t_estrella:.2f}", output_dir=out_dir)
    print("\nComparativa con umbral 0.5 en TEST:")
    evaluate_model(modelo_val, X_test, y_test, threshold=0.5,
                   label="umbral_0.50", output_dir=out_dir)
    plot_confusion_matrix(modelo_val, X_test, y_test, t_estrella,
                          out_dir / "matriz_confusion_umbral.png",
                          title="Punto de operación (alta precisión)")

    with open(out_dir / "umbral_elegido.json", "w", encoding="utf-8") as f:
        json.dump({"t_estrella": t_estrella,
                   "regla": "max precision con recall >= recall@0.5 (validación)",
                   "precision_val": round(float(precs[idx_estrella]), 4),
                   "recall_val": round(float(recs[idx_estrella]), 4)},
                  f, indent=2, ensure_ascii=False)
    print(f"  [json] {out_dir / 'umbral_elegido.json'}")
    print("\nSelección de umbral completada.")


if __name__ == "__main__":
    main()
