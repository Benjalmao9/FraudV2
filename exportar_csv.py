import pandas as pd
import config
from unified_native import build_unified

OUT = config.RESULTS_DIR / "unified_native" / "unified_native_completo.csv"
OUT.parent.mkdir(parents=True, exist_ok=True)

print("Construyendo dataset...")
X_train, X_test, y_train, y_test, src_train, src_test = build_unified(False)

train_df = X_train.copy()
train_df["is_fraud"] = y_train.values
train_df["source"]   = src_train.values
train_df["split"]    = "train"

test_df = X_test.copy()
test_df["is_fraud"] = y_test.values
test_df["source"]   = src_test.values
test_df["split"]    = "test"

full_df = pd.concat([train_df, test_df], ignore_index=True)
print(f"Dataset: {len(full_df):,} filas x {full_df.shape[1]} columnas")

print(f"Guardando CSV en {OUT} ...")
full_df.to_csv(OUT, index=False)
size_gb = OUT.stat().st_size / 1024**3
print(f"Listo. Tamano: {size_gb:.2f} GB")
print(f"Ruta: {OUT}")
