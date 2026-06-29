"""
Evaluación con métricas para clases desbalanceadas.

Igual que en fase 1: la accuracy se reporta pero NO se usa para decidir;
las métricas que mandan son precision/recall/F1 de la clase fraude y AUC-PR.
"""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # backend sin ventana (solo guardar PNG)
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)


def evaluate_model(model, X_test, y_test, threshold: float = 0.5,
                   label: str = "modelo", output_dir: Path | None = None) -> dict:
    """Calcula métricas sobre test con el umbral dado y (opcional) las persiste."""
    y_proba = model.predict_proba(X_test)[:, 1]
    y_pred = (y_proba >= threshold).astype(int)

    metricas = {
        "modelo": label,
        "umbral": threshold,
        "accuracy": round(accuracy_score(y_test, y_pred), 4),
        "precision_fraude": round(precision_score(y_test, y_pred, zero_division=0), 4),
        "recall_fraude": round(recall_score(y_test, y_pred), 4),
        "f1_fraude": round(f1_score(y_test, y_pred), 4),
        "auc_roc": round(roc_auc_score(y_test, y_proba), 4),
        "auc_pr": round(average_precision_score(y_test, y_proba), 4),
    }

    cm = confusion_matrix(y_test, y_pred)
    print(f"\n  [{label}] umbral={threshold} | matriz de confusión [real x pred]:")
    print(f"  {cm}")
    for k, v in metricas.items():
        if k not in ("modelo", "umbral"):
            print(f"  {k:18s}: {v}")

    if output_dir is not None:
        output_dir.mkdir(parents=True, exist_ok=True)
        ruta = output_dir / f"metricas_{label}.json"
        with open(ruta, "w", encoding="utf-8") as f:
            json.dump({**metricas, "matriz_confusion": cm.tolist()}, f,
                      indent=2, ensure_ascii=False)
        print(f"  [json] {ruta}")

    return metricas


def plot_confusion_matrix(model, X_test, y_test, threshold: float,
                          output_path: Path, title: str = "Matriz de confusión") -> None:
    """Guarda la matriz de confusión como figura."""
    y_pred = (model.predict_proba(X_test)[:, 1] >= threshold).astype(int)
    cm = confusion_matrix(y_test, y_pred)

    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    im = ax.imshow(cm, cmap="Blues")
    for (i, j), v in np.ndenumerate(cm):
        color = "white" if v > cm.max() / 2 else "black"
        ax.text(j, i, f"{v:,}", ha="center", va="center", color=color, fontsize=12)
    ax.set_xticks([0, 1], ["Legítimo", "Fraude"])
    ax.set_yticks([0, 1], ["Legítimo", "Fraude"])
    ax.set_xlabel("Predicción")
    ax.set_ylabel("Real")
    ax.set_title(f"{title} (umbral={threshold})")
    fig.colorbar(im)
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=120)
    plt.close(fig)
    print(f"  [figura] {output_path}")


def plot_precision_recall_curve(model, X_test, y_test, output_path: Path,
                                label: str = "XGBoost") -> None:
    """Curva precision-recall: la visión honesta del desempeño bajo desbalance."""
    y_proba = model.predict_proba(X_test)[:, 1]
    prec, rec, _ = precision_recall_curve(y_test, y_proba)
    ap = average_precision_score(y_test, y_proba)
    base = y_test.mean()  # precisión de un clasificador aleatorio

    fig, ax = plt.subplots(figsize=(6.5, 5))
    ax.plot(rec, prec, lw=2, label=f"{label} (AUC-PR={ap:.3f})")
    ax.axhline(base, ls="--", color="gray", label=f"Azar ({base:.4f})")
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title("Curva Precision-Recall (test)")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=120)
    plt.close(fig)
    print(f"  [figura] {output_path}")
