"""
Exploración inicial de unified_schema.csv — Fase 2 (FraudV2).

Objetivo: entender estructura, desbalance, cardinalidades y riesgos de fuga
ANTES de diseñar el preprocesamiento. Solo lectura, no modifica nada.
"""

import pandas as pd

DATA_PATH = r"C:\Users\benja\Downloads\unified_schema.csv"

print("Cargando dataset (2.4M filas, ~400 MB)...")
df = pd.read_csv(DATA_PATH)

print("\n" + "=" * 70)
print("ESTRUCTURA GENERAL")
print("=" * 70)
print(f"  Filas: {len(df):,} | Columnas: {len(df.columns)}")
print(f"  Memoria: {df.memory_usage(deep=True).sum() / 1e6:,.0f} MB")
print(f"\n  Tipos:\n{df.dtypes.to_string()}")

print("\n" + "=" * 70)
print("NULOS POR COLUMNA")
print("=" * 70)
nulos = df.isna().sum()
print(nulos[nulos > 0].to_string() if nulos.any() else "  Sin nulos.")

print("\n" + "=" * 70)
print("DESBALANCE GLOBAL")
print("=" * 70)
conteo = df["is_fraud"].value_counts()
pct_fraude = df["is_fraud"].mean() * 100
print(f"  Legítimas: {conteo.get(0, 0):,} | Fraudes: {conteo.get(1, 0):,}")
print(f"  % fraude: {pct_fraude:.4f}%  (ratio {conteo.get(0, 0) / max(conteo.get(1, 1), 1):.1f}:1)")

print("\n" + "=" * 70)
print("FRAUDE POR FUENTE (source)")
print("=" * 70)
por_fuente = df.groupby("source").agg(
    filas=("is_fraud", "size"),
    fraudes=("is_fraud", "sum"),
    pct_fraude=("is_fraud", lambda s: 100 * s.mean()),
)
print(por_fuente.to_string(float_format=lambda x: f"{x:,.3f}"))

print("\n" + "=" * 70)
print("CARDINALIDAD DE CATEGÓRICAS / IDs")
print("=" * 70)
for col in ["transaction_id", "user_id", "account_id", "transaction_type",
            "country", "city", "device_id", "channel", "ip_address",
            "auth_status", "source"]:
    nun = df[col].nunique()
    top = df[col].value_counts().head(3)
    top_str = ", ".join(f"{v} ({c:,})" for v, c in top.items())
    print(f"  {col:18s}: {nun:>9,} únicos | top: {top_str}")

print("\n" + "=" * 70)
print("NUMÉRICAS: amount / lat / lon")
print("=" * 70)
print(df[["amount", "location_lat", "location_lon"]].describe().to_string(float_format=lambda x: f"{x:,.2f}"))

print("\n" + "=" * 70)
print("TIMESTAMP")
print("=" * 70)
ts = pd.to_datetime(df["timestamp"], errors="coerce")
print(f"  Rango: {ts.min()}  ->  {ts.max()}")
print(f"  No parseables: {ts.isna().sum():,}")

# Riesgo de fuga: ¿el fraude se concentra por fuente en valores triviales?
print("\n" + "=" * 70)
print("CRUCES RÁPIDOS CON LA ETIQUETA (posibles atajos/fugas)")
print("=" * 70)
for col in ["transaction_type", "channel", "auth_status"]:
    tabla = df.groupby(col)["is_fraud"].agg(["size", "mean"])
    tabla["mean"] *= 100
    tabla.columns = ["filas", "% fraude"]
    print(f"\n  --- {col} ---")
    print(tabla.to_string(float_format=lambda x: f"{x:,.3f}"))

print("\nExploración completada.")
