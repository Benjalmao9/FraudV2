"""
Construcción, entrenamiento y persistencia del modelo XGBoost.

Mismas decisiones que la fase 1 (validadas allí):
- tree_method="hist" -> CPU, sin GPU.
- scale_pos_weight = negativos/positivos -> compensa el desbalance sin resampling.
"""

import json
from pathlib import Path

import joblib
from xgboost import XGBClassifier


def compute_scale_pos_weight(y_train) -> float:
    """Peso de la clase positiva = negativos / positivos (sobre el train)."""
    positivos = int((y_train == 1).sum())
    negativos = int((y_train == 0).sum())
    spw = negativos / positivos
    print(f"  Negativos={negativos:,} | Positivos={positivos:,} => scale_pos_weight={spw:.2f}")
    return spw


def build_model(params: dict, scale_pos_weight: float) -> XGBClassifier:
    """Crea el clasificador con los parámetros de config + peso de clase."""
    return XGBClassifier(**params, scale_pos_weight=scale_pos_weight)


def train_model(model: XGBClassifier, X_train, y_train) -> XGBClassifier:
    """Entrena y devuelve el modelo (en CPU; puede tardar con 2.4M filas)."""
    print(f"  Entrenando sobre {len(X_train):,} filas x {X_train.shape[1]} features...")
    model.fit(X_train, y_train)
    print("  Entrenamiento completado.")
    return model


def save_model(model: XGBClassifier, output_dir: Path, name: str = "modelo_xgb") -> None:
    """Guarda el modelo en .joblib (uso en Python) y .json (formato nativo XGBoost)."""
    output_dir.mkdir(parents=True, exist_ok=True)
    ruta_joblib = output_dir / f"{name}.joblib"
    ruta_json = output_dir / f"{name}.json"
    joblib.dump(model, ruta_joblib)
    model.save_model(ruta_json)
    print(f"  Modelo guardado: {ruta_joblib}")
    print(f"  Modelo guardado: {ruta_json}")


def save_params(params: dict, output_path: Path) -> None:
    """Persiste los hiperparámetros usados (trazabilidad para el reporte)."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(params, f, indent=2, ensure_ascii=False)
    print(f"  Parámetros guardados: {output_path}")
