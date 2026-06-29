"""
Exporta el dataset unificado nativo (outer join) a archivo.
Genera dos formatos:
  - CSV  (compatible con Excel/cualquier herramienta)
  - Parquet (10-20x más pequeño, recomendado para compartir)

El archivo incluye todas las columnas del outer join (90 features),
más la columna 'is_fraud' (etiqueta) y 'source' (fuente de origen),
y una columna 'split' que indica si la fila fue train o test.

Uso:  python exportar_unificado.py
"""

import sys
import pandas as pd
from pathlib import Path

import config
from unified_native import build_unified

OUT_DIR = config.RESULTS_DIR / "unified_native"
OUT_DIR.mkdir(parents=True, exist_ok=True)

print("Construyendo el dataset unificado nativo...")
X_train, X_test, y_train, y_test, src_train, src_test = build_unified(False)

print(f"  Train: {len(X_train):,} filas x {X_train.shape[1]} columnas")
print(f"  Test:  {len(X_test):,} filas x {X_test.shape[1]} columnas")

# Reconstruir DataFrames completos con etiqueta y fuente
train_df = X_train.copy()
train_df["is_fraud"] = y_train.values
train_df["source"]   = src_train.values
train_df["split"]    = "train"

test_df = X_test.copy()
test_df["is_fraud"] = y_test.values
test_df["source"]   = src_test.values
test_df["split"]    = "test"

full_df = pd.concat([train_df, test_df], ignore_index=True)
print(f"\n  Dataset completo: {len(full_df):,} filas x {full_df.shape[1]} columnas")
print(f"  Fraude global: {full_df['is_fraud'].mean():.4%}")
print(f"  Fuentes: {sorted(full_df['source'].unique())}")

# ── Parquet (recomendado para compartir) ──────────────────────────────
out_parquet = OUT_DIR / "unified_native_completo.parquet"
print(f"\nGuardando Parquet en {out_parquet} ...")
full_df.to_parquet(out_parquet, index=False, compression="snappy")
size_mb = out_parquet.stat().st_size / 1024**2
print(f"  Tamaño: {size_mb:.1f} MB")

# ── CSV separado por split (train / test) ────────────────────────────
# Descomenta las lineas de abajo si necesitas CSV en vez de Parquet:
# out_csv = OUT_DIR / "unified_native_completo.csv"
# print(f"Guardando CSV en {out_csv} ...")
# full_df.to_csv(out_csv, index=False)
# size_csv_mb = out_csv.stat().st_size / 1024**2
# print(f"  Tamaño CSV: {size_csv_mb:.1f} MB")

print("\nExportacion completada.")
print(f"  Archivo: {out_parquet}")
print("  Para leer en Python: pd.read_parquet('unified_native_completo.parquet')")
print("  Para leer en R:      arrow::read_parquet('unified_native_completo.parquet')")
