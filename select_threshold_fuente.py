"""
Selección rigurosa de umbral por fuente — FraudV2.

Aplica la misma metodología validada en fase 1:
  1) Split 80/20 (reproducible: mismo RANDOM_STATE).
  2) Del 80% de train, se aparta 25% como VALIDACIÓN — el test nunca se toca.
  3) Se RE-ENTRENA la mejor config tuned (mejores_params.json) sobre el 75%.
  4) Se barre el umbral 0.01-0.99 en validación y se elige t* =
     máxima precision cuyo recall >= recall@0.5.
  5) Evaluación ÚNICA sobre test con t*.

Uso:  python select_threshold_fuente.py sparkov
      python select_threshold_fuente.py paysim
      python select_threshold_fuente.py ulb
      python select_threshold_fuente.py baf
"""

import json
import sys
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
from sklearn.metrics import precision_score, recall_score
from sklearn.model_selection import train_test_split

matplotlib.use("Agg")
import matplotlib.pyplot as plt

import config
from src.evaluation import evaluate_model, plot_confusion_matrix
from src.model import build_model, compute_scale_pos_weight, train_model

DOWNLOADS = Path(r"C:\Users\benja\Downloads")

DATASETS = {
    "ulb":     {"path": DOWNLOADS / "ulb_clean.csv",     "drop": ["source"]},
    "cc2023":  {"path": DOWNLOADS / "cc2023_clean.csv",  "drop": ["source", "id"]},
    "sparkov": {"path": DOWNLOADS / "sparkov_clean.csv", "drop": ["source"]},
    "paysim":  {"path": DOWNLOADS / "paysim_clean.csv",  "drop": ["source", "nameOrig", "nameDest"]},
    "baf":     {"path": DOWNLOADS / "baf_clean.csv",     "drop": ["source"]},
}
TARGET = "label"


def load_source(nombre: str):
    spec = DATASETS[nombre]
    print(f"  Cargando {spec['path'].name}...")
    df = pd.read_csv(spec["path"])
    df = df.drop(columns=[c for c in spec["drop"] if c in df.columns])
    y = df[TARGET].astype(np.int8)
    X = df.drop(columns=[TARGET])
    X = X.drop(columns=X.select_dtypes(exclude="number").columns.tolist())
    for col in X.select_dtypes("float64").columns:
        X[col] = X[col].astype(np.float32)
    return X, y


def sweep(y_true, y_proba, thresholds):
    precs, recs = [], []
    for t in thresholds:
        y_pred = (y_proba >= t).astype(int)
        precs.append(precision_score(y_true, y_pred, zero_division=0))
        recs.append(recall_score(y_true, y_pred, zero_division=0))
    return np.array(precs), np.array(recs)


def main(nombre: str):
    print("=" * 70)
    print(f"SELECCIÓN DE UMBRAL — {nombre.upper()}")
    print("=" * 70)

    out_dir = config.RESULTS_DIR / "por_fuente" / nombre / "umbral"
    out_dir.mkdir(parents=True, exist_ok=True)

    params_path = config.RESULTS_DIR / "por_fuente" / nombre / "mejores_params.json"
    if not params_path.exists():
        print(f"  ERROR: no se encontraron mejores_params.json en {params_path}")
        return

    with open(params_path, encoding="utf-8") as f:
        mejores_params = json.load(f)
    print(f"  Params tuned cargados: {mejores_params}")

    X, y = load_source(nombre)

    # ---- split 80/20 (idéntico al de tune_por_fuente.py) ----------------
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=config.TEST_SIZE,
        stratify=y, random_state=config.RANDOM_STATE,
    )
    print(f"  Train: {len(X_train):,} | Test: {len(X_test):,} "
          f"| % fraude train: {y_train.mean():.4%}")

    # ---- split interno train-fit / validación ---------------------------
    X_fit, X_val, y_fit, y_val = train_test_split(
        X_train, y_train, test_size=0.25,
        stratify=y_train, random_state=config.RANDOM_STATE,
    )
    print(f"  Train-fit: {len(X_fit):,} | Validación: {len(X_val):,}")

    # ---- re-entrenar la mejor config sobre el 75% -----------------------
    params = {**config.XGB_PARAMS, **mejores_params}
    params["n_estimators"] = int(params["n_estimators"])
    params["max_depth"] = int(params["max_depth"])
    spw = compute_scale_pos_weight(y_fit)
    modelo = build_model(params, scale_pos_weight=spw)
    modelo = train_model(modelo, X_fit, y_fit)

    # ---- barrido de umbral en VALIDACIÓN --------------------------------
    proba_val = modelo.predict_proba(X_val)[:, 1]
    thresholds = np.arange(0.01, 1.0, 0.01)
    precs, recs = sweep(y_val, proba_val, thresholds)

    recall_ref = recs[np.argmin(np.abs(thresholds - 0.5))]
    candidatos = np.where(recs >= recall_ref)[0]
    idx_star = candidatos[np.argmax(precs[candidatos])]
    t_star = float(thresholds[idx_star])
    print(f"\n  Recall ref (umbral 0.5, val): {recall_ref:.4f}")
    print(f"  t* = {t_star:.2f}  ->  precision(val) {precs[idx_star]:.4f} "
          f"| recall(val) {recs[idx_star]:.4f}")

    # ---- figura del barrido ---------------------------------------------
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.plot(thresholds, precs, label="Precision (validación)", lw=2)
    ax.plot(thresholds, recs,  label="Recall (validación)", lw=2)
    ax.axvline(t_star, ls="--", color="red", label=f"t* = {t_star:.2f}")
    ax.set_xlabel("Umbral"); ax.set_ylabel("Métrica")
    ax.set_title(f"Barrido de umbral — {nombre}")
    ax.legend(); ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_dir / "barrido_umbral.png", dpi=120)
    plt.close(fig)

    # ---- evaluación final en TEST (una sola vez) ------------------------
    print(f"\n  Evaluación en TEST con t*={t_star:.2f}:")
    m_tstar = evaluate_model(modelo, X_test, y_test, threshold=t_star,
                             label=f"{nombre}_umbral_{t_star:.2f}",
                             output_dir=out_dir)
    print(f"\n  Evaluación en TEST con umbral base 0.5:")
    m_base = evaluate_model(modelo, X_test, y_test, threshold=0.5,
                            label=f"{nombre}_umbral_0.50",
                            output_dir=out_dir)
    plot_confusion_matrix(modelo, X_test, y_test, t_star,
                          out_dir / "matriz_confusion_tstar.png",
                          title=f"{nombre} — punto operación (alta precisión)")

    resumen = {
        "fuente": nombre,
        "t_star": t_star,
        "precision_val": round(float(precs[idx_star]), 4),
        "recall_val":    round(float(recs[idx_star]),  4),
        "recall_ref":    round(float(recall_ref),      4),
        "test_umbral_base": {k: m_base[k]  for k in ("precision_fraude","recall_fraude","f1_fraude","auc_pr")},
        "test_umbral_tstar": {k: m_tstar[k] for k in ("precision_fraude","recall_fraude","f1_fraude","auc_pr")},
    }
    with open(out_dir / "umbral_elegido.json", "w", encoding="utf-8") as f:
        json.dump(resumen, f, indent=2, ensure_ascii=False)
    print(f"\n  [json] {out_dir / 'umbral_elegido.json'}")
    print(f"  [figura] {out_dir / 'barrido_umbral.png'}")
    print(f"\n  RESUMEN {nombre.upper()}:")
    print(f"    Umbral 0.50  ->  precision {m_base['precision_fraude']:.4f}  "
          f"recall {m_base['recall_fraude']:.4f}")
    print(f"    Umbral t*={t_star:.2f} ->  precision {m_tstar['precision_fraude']:.4f}  "
          f"recall {m_tstar['recall_fraude']:.4f}")
    print(f"\nSelección de umbral completada para {nombre}.")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Uso: python select_threshold_fuente.py <fuente>")
        print("Fuentes disponibles:", list(DATASETS.keys()))
        sys.exit(1)
    main(sys.argv[1].lower())
