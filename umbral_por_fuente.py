"""
Umbrales POR FUENTE — FraudV2 (técnica #1 para subir precisión).

Diagnóstico: con umbral global 0.5, el 82% de los falsos positivos del
unificado nativo viene de BAF (precision 0.17 en esa fuente). Un único
umbral global es subóptimo cuando las fuentes tienen perfiles tan distintos.
En producción la fuente SIEMPRE se conoce -> umbral por fuente es operable.

Metodología (sin tocar test):
  1) El train del unificado se parte en train-fit (75%) / validación (25%).
  2) Se entrena con los MEJORES params de Optuna sobre train-fit.
  3) Por fuente, se barre el umbral en SU subconjunto de validación y se
     elige t*_s = argmax F0.5 (la F-beta que pondera precision 2x recall:
     perfil de alta precisión, regla única y defendible para todas las fuentes).
  4) En test se evalúa el modelo Optuna final (entrenado en train completo)
     con tres políticas: umbral global 0.5, umbral global F0.5 y umbrales
     por fuente -> se comparan.

Uso:  python umbral_por_fuente.py
"""

import json

import joblib
import matplotlib
import numpy as np
import pandas as pd
from sklearn.metrics import precision_score, recall_score
from sklearn.model_selection import train_test_split

matplotlib.use("Agg")
import matplotlib.pyplot as plt

import config
from src.model import build_model, compute_scale_pos_weight, train_model
from unified_native import build_unified

OUT_DIR = config.RESULTS_DIR / "unified_native" / "umbral_por_fuente"
OPTUNA_DIR = config.RESULTS_DIR / "unified_native" / "optuna"
THRESHOLDS = np.arange(0.01, 1.0, 0.01)


def f05(p: np.ndarray, r: np.ndarray) -> np.ndarray:
    """F0.5: media armónica ponderada que pesa la precision el doble."""
    denom = 0.25 * p + r
    return np.where(denom > 0, 1.25 * p * r / denom, 0.0)


def sweep(y_true, proba):
    precs, recs = [], []
    for t in THRESHOLDS:
        y_pred = (proba >= t).astype(int)
        precs.append(precision_score(y_true, y_pred, zero_division=0))
        recs.append(recall_score(y_true, y_pred, zero_division=0))
    return np.array(precs), np.array(recs)


def global_metrics(y_true, y_pred) -> dict:
    return {
        "precision": round(precision_score(y_true, y_pred, zero_division=0), 4),
        "recall": round(recall_score(y_true, y_pred), 4),
        "f1": round(2 * precision_score(y_true, y_pred, zero_division=0)
                    * recall_score(y_true, y_pred)
                    / max(precision_score(y_true, y_pred, zero_division=0)
                          + recall_score(y_true, y_pred), 1e-12), 4),
        "alarmas": int(y_pred.sum()),
        "falsos_positivos": int(((y_pred == 1) & (y_true == 0)).sum()),
    }


def main():
    print("=" * 70)
    print("FRAUDV2 — UMBRALES POR FUENTE (regla F0.5 en validación)")
    print("=" * 70)
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    with open(OPTUNA_DIR / "historial_trials.json", encoding="utf-8") as f:
        mejores_params = json.load(f)["mejores_params"]
    print(f"  Params Optuna: {mejores_params}")

    X_train, X_test, y_train, y_test, src_train, src_test = build_unified(False)

    # ---- 1-2) modelo de selección entrenado en train-fit -----------------
    X_fit, X_val, y_fit, y_val, _, src_val = train_test_split(
        X_train, y_train, src_train, test_size=0.25,
        stratify=y_train, random_state=config.RANDOM_STATE,
    )
    print(f"\n  Train-fit: {len(X_fit):,} | Validación: {len(X_val):,}")
    params = {**config.XGB_PARAMS, **mejores_params}
    spw_fit = compute_scale_pos_weight(y_fit)
    modelo_val = build_model(params, scale_pos_weight=spw_fit)
    modelo_val = train_model(modelo_val, X_fit, y_fit)
    del X_fit, y_fit

    proba_val = modelo_val.predict_proba(X_val)[:, 1]
    y_val = y_val.reset_index(drop=True)
    src_val = src_val.reset_index(drop=True)
    del modelo_val, X_val

    # ---- 3) t*_s por fuente (argmax F0.5 en validación) ------------------
    print("\n  Umbral óptimo por fuente (validación, regla F0.5):")
    umbrales = {}
    filas_val = []
    for fuente in sorted(src_val.unique()):
        mask = (src_val == fuente).to_numpy()
        p, r = sweep(y_val[mask], proba_val[mask])
        idx = int(np.argmax(f05(p, r)))
        umbrales[fuente] = float(THRESHOLDS[idx])
        filas_val.append({"fuente": fuente, "t_star": umbrales[fuente],
                          "precision_val": round(p[idx], 4),
                          "recall_val": round(r[idx], 4)})
        print(f"    {fuente:8s}: t*={umbrales[fuente]:.2f} "
              f"(val: precision {p[idx]:.4f}, recall {r[idx]:.4f})")

    # Umbral GLOBAL F0.5 (para comparar la misma regla sin segmentar).
    p_g, r_g = sweep(y_val, proba_val)
    idx_g = int(np.argmax(f05(p_g, r_g)))
    t_global = float(THRESHOLDS[idx_g])
    print(f"\n  Umbral global F0.5 (comparación): t={t_global:.2f}")
    del proba_val, y_val, src_val

    # ---- 4) evaluación en TEST con el modelo Optuna final ----------------
    print("\n  Cargando modelo Optuna (train completo) para evaluar en test...")
    modelo = joblib.load(OPTUNA_DIR / "modelo_unified_native_optuna.joblib")
    proba_test = modelo.predict_proba(X_test)[:, 1]
    y_test = y_test.reset_index(drop=True)
    src_test = src_test.reset_index(drop=True)

    politicas = {}
    politicas["global_0.50"] = (proba_test >= 0.5).astype(int)
    politicas[f"global_F05_{t_global:.2f}"] = (proba_test >= t_global).astype(int)
    y_pred_pf = np.zeros(len(y_test), dtype=int)
    for fuente, t in umbrales.items():
        mask = (src_test == fuente).to_numpy()
        y_pred_pf[mask] = (proba_test[mask] >= t).astype(int)
    politicas["por_fuente"] = y_pred_pf

    print("\n" + "=" * 70)
    print("COMPARACIÓN DE POLÍTICAS DE UMBRAL (test, modelo Optuna)")
    print("=" * 70)
    tabla = []
    for nombre, y_pred in politicas.items():
        m = global_metrics(y_test.to_numpy(), y_pred)
        tabla.append({"politica": nombre, **m})
    tabla = pd.DataFrame(tabla)
    print(tabla.to_string(index=False))

    # Por fuente con la política por fuente (la vista honesta).
    print("\n  Desglose por fuente (política por_fuente):")
    filas_pf = []
    for fuente, t in umbrales.items():
        mask = (src_test == fuente).to_numpy()
        yt = y_test[mask].to_numpy()
        yp = y_pred_pf[mask]
        filas_pf.append({
            "fuente": fuente, "t_star": t,
            "precision": round(precision_score(yt, yp, zero_division=0), 4),
            "recall": round(recall_score(yt, yp, zero_division=0), 4),
            "fp": int(((yp == 1) & (yt == 0)).sum()),
        })
    tabla_pf = pd.DataFrame(filas_pf)
    print(tabla_pf.to_string(index=False))

    # ---- persistencia -----------------------------------------------------
    tabla.to_csv(OUT_DIR / "comparacion_politicas.csv", index=False)
    tabla_pf.to_csv(OUT_DIR / "desglose_por_fuente.csv", index=False)
    with open(OUT_DIR / "umbrales_por_fuente.json", "w", encoding="utf-8") as f:
        json.dump({"regla": "argmax F0.5 en validación (por fuente)",
                   "umbrales": umbrales, "umbral_global_f05": t_global,
                   "seleccion_validacion": filas_val}, f, indent=2,
                  ensure_ascii=False)

    fig, ax = plt.subplots(figsize=(7, 4.5))
    x = np.arange(len(tabla))
    ax.bar(x - 0.2, tabla["precision"], 0.4, label="Precision")
    ax.bar(x + 0.2, tabla["recall"], 0.4, label="Recall")
    ax.set_xticks(x, tabla["politica"], rotation=15)
    ax.set_ylim(0.85, 1.0)
    ax.set_title("Políticas de umbral — unificado nativo (test)")
    ax.legend(); ax.grid(alpha=0.3, axis="y")
    fig.tight_layout()
    fig.savefig(OUT_DIR / "comparacion_politicas.png", dpi=120)
    plt.close(fig)

    print(f"\n  [csv] {OUT_DIR / 'comparacion_politicas.csv'}")
    print(f"  [json] {OUT_DIR / 'umbrales_por_fuente.json'}")
    print(f"  [figura] {OUT_DIR / 'comparacion_politicas.png'}")
    print("\nUmbrales por fuente completado.")


if __name__ == "__main__":
    main()
