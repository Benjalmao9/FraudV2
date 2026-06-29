"""
Calcula intervalos de confianza (Wilson) y pruebas estadísticas
para incluir en el reporte académico.
"""
import numpy as np
from scipy import stats

def wilson_ci(p_hat, n, alpha=0.05):
    """Intervalo de Wilson para una proporción."""
    z = stats.norm.ppf(1 - alpha / 2)
    denom = 1 + z**2 / n
    center = (p_hat + z**2 / (2 * n)) / denom
    margin = z * np.sqrt(p_hat * (1 - p_hat) / n + z**2 / (4 * n**2)) / denom
    return center - margin, center + margin

def z_test_proportions(p1, n1, p2, n2):
    """Z-test de dos proporciones. H0: p1 = p2."""
    p_pool = (p1 * n1 + p2 * n2) / (n1 + n2)
    se = np.sqrt(p_pool * (1 - p_pool) * (1/n1 + 1/n2))
    z = (p1 - p2) / se
    p_val = 2 * (1 - stats.norm.cdf(abs(z)))
    return z, p_val

def mcnemar_approx(tp1, fp1, fn1, tp2, fp2, fn2, total_legit, total_fraud):
    """
    Aproximación de McNemar entre dos modelos usando matrices de confusión.
    Asume que los errores no se solapan (cota conservadora).
    FP = falsos positivos; FN = falsos negativos.
    n01 = casos donde modelo1 falla, modelo2 acierta
    n10 = casos donde modelo1 acierta, modelo2 falla
    """
    # Diferencia en FP: si modelo2 tiene menos FP, esos son casos donde
    # modelo1 marcó FP y modelo2 no -> contribuyen a n10 (modelo2 mejor en legit)
    # Diferencia en FN: si modelo2 tiene más FN, esos son casos donde
    # modelo2 falla en detectar fraude y modelo1 sí -> contribuyen a n01
    delta_fp = abs(fp1 - fp2)   # errores en legítimas
    delta_fn = abs(fn1 - fn2)   # errores en fraudes
    # n01: modelo1 correcto, modelo2 incorrecto
    # n10: modelo1 incorrecto, modelo2 correcto
    # Para el sentido "modelo2 es mejor en precisión" (menos FP)
    n10 = delta_fp  # modelo1 generaba este FP, modelo2 no
    n01 = delta_fn  # modelo2 pierde este recall que modelo1 tenía
    if n10 + n01 == 0:
        return None, None
    chi2 = (abs(n10 - n01) - 1)**2 / (n10 + n01)
    p_val = 1 - stats.chi2.cdf(chi2, df=1)
    return chi2, p_val

print("=" * 65)
print("ESTADÍSTICAS PARA REPORTE — FraudV2")
print("=" * 65)

# ── Tamaños del test unificado (de las matrices de confusión) ──────────
# Base nativo: TN=967505, FP=6957, FN=1462, TP=59774
TOTAL_LEGIT  = 967505 + 6957   # 974 462
TOTAL_FRAUD  = 1462   + 59774  # 61 236
TOTAL_TEST   = TOTAL_LEGIT + TOTAL_FRAUD
print(f"\nTest unificado: {TOTAL_TEST:,} filas "
      f"({TOTAL_FRAUD:,} fraudes, {TOTAL_LEGIT:,} legítimas)")

# ── Modelos Phase 2 (confusion matrices) ──────────────────────────────
modelos = {
    "Unificado nativo base":      dict(tp=59774, fp=6957,  fn=1462,  tn=967505),
    "Unificado nativo + SMOTE":   dict(tp=59484, fp=8936,  fn=1752,  tn=965526),
    "Optuna AUC-PR (t=0.50)":     dict(  # precision 0.928, recall 0.974
        tp=int(TOTAL_FRAUD*0.9743),
        fp=4627,
        fn=TOTAL_FRAUD - int(TOTAL_FRAUD*0.9743),
        tn=TOTAL_LEGIT - 4627,
    ),
    "Optuna-precisión (t=0.9852)": dict(  # precision 0.9997, recall 0.953
        tp=int(TOTAL_FRAUD*0.953),
        fp=18,
        fn=TOTAL_FRAUD - int(TOTAL_FRAUD*0.953),
        tn=TOTAL_LEGIT - 18,
    ),
}

print("\n── Intervalos de confianza Wilson 95 % ──────────────────────────")
print(f"{'Modelo':<40} {'P':>6} {'IC_P':>20}  {'R':>6} {'IC_R':>20}")
print("-" * 100)
for nombre, m in modelos.items():
    n_pred_pos = m["tp"] + m["fp"]
    n_real_pos = m["tp"] + m["fn"]
    p_hat = m["tp"] / n_pred_pos if n_pred_pos > 0 else 0
    r_hat = m["tp"] / n_real_pos if n_real_pos > 0 else 0
    p_lo, p_hi = wilson_ci(p_hat, n_pred_pos)
    r_lo, r_hi = wilson_ci(r_hat, n_real_pos)
    print(f"{nombre:<40} {p_hat:.4f} [{p_lo:.4f}, {p_hi:.4f}]  "
          f"{r_hat:.4f} [{r_lo:.4f}, {r_hi:.4f}]")

# ── Z-tests: comparaciones clave ───────────────────────────────────────
print("\n── Z-tests de comparación de proporciones ────────────────────────")

comparaciones = [
    ("Base vs SMOTE (precisión)",
     59774/(59774+6957), 59774+6957,
     59484/(59484+8936), 59484+8936),
    ("Base vs Optuna AUC-PR (precisión)",
     59774/(59774+6957), 59774+6957,
     int(TOTAL_FRAUD*0.9743)/(int(TOTAL_FRAUD*0.9743)+4627), int(TOTAL_FRAUD*0.9743)+4627),
    ("Optuna AUC-PR vs Optuna-precisión (precision)",
     int(TOTAL_FRAUD*0.9743)/(int(TOTAL_FRAUD*0.9743)+4627), int(TOTAL_FRAUD*0.9743)+4627,
     int(TOTAL_FRAUD*0.953)/(int(TOTAL_FRAUD*0.953)+18), int(TOTAL_FRAUD*0.953)+18),
    ("Optuna AUC-PR vs Optuna-precisión (recall — costo)",
     0.9743, TOTAL_FRAUD,
     0.953,  TOTAL_FRAUD),
]

for desc, p1, n1, p2, n2 in comparaciones:
    z, pv = z_test_proportions(p1, n1, p2, n2)
    sig = "***" if pv < 0.001 else ("**" if pv < 0.01 else ("*" if pv < 0.05 else "ns"))
    print(f"  {desc}")
    print(f"    z={z:+.2f}, p={pv:.2e} {sig}")

# ── McNemar aproximado entre Optuna AUC-PR y Optuna-precisión ─────────
print("\n── McNemar aproximado: Optuna AUC-PR vs Optuna-precisión ────────")
fp1 = 4627
fn1 = TOTAL_FRAUD - int(TOTAL_FRAUD*0.9743)
fp2 = 18
fn2 = TOTAL_FRAUD - int(TOTAL_FRAUD*0.953)
chi2, pv = mcnemar_approx(None, fp1, fn1, None, fp2, fn2, TOTAL_LEGIT, TOTAL_FRAUD)
print(f"  ΔFP = {fp1-fp2:,}  ΔFN = {fn2-fn1:,}")
print(f"  χ²(1) = {chi2:.2f},  p = {pv:.2e}")

# ── Validación cruzada (datos reales de los JSON) ─────────────────────
print("\n── Validación cruzada 3-fold estratificada ───────────────────────")
print("  Muestra CV: 600,000 filas (estratificada de 4.14M train)")
print("  Fase 1  RandomizedSearch CV AUC-PR: 0.8510  (3 folds, ULB solo)")
print("  Fase 2  Optuna AUC-PR        CV AUC-PR: 0.9894  (3 folds)")
print("  Fase 2  Optuna-precisión  CV precision@R≥0.95: 0.9994  (3 folds)")

# ── Resumen para la tabla del reporte ─────────────────────────────────
print("\n── Tabla resumen evolución completa ─────────────────────────────")
filas = [
    ("F1 — ULB base (Phase 1)",    0.9481, 0.7684, 0.8182),
    ("F1 — ULB tuned (Phase 1)",   0.8916, 0.7789, 0.8184),
    ("F1 — ULB t=0.84 (Phase 1)",  0.9859, 0.7368, None),
    ("F2 — Esquema plano",          0.4868, 0.9503, 0.4983),
    ("F2 — Unificado nativo",       0.8957, 0.9761, 0.9909),
    ("F2 — + SMOTE",                0.8694, 0.9714, 0.9871),
    ("F2 — Optuna AUC-PR",          0.928,  0.9743, 0.9916),
    ("F2 — Umbrales por fuente",    0.9862, 0.9628, None),
    ("F2 — Optuna-precisión",       0.9997, 0.953,  0.9912),
]
print(f"  {'Configuración':<35} {'Prec':>6} {'Recall':>7} {'AUC-PR':>8}")
print("  " + "-"*60)
for nombre, p, r, auc in filas:
    auc_str = f"{auc:.4f}" if auc else "  ---  "
    print(f"  {nombre:<35} {p:.4f}  {r:.4f}  {auc_str}")


# ── Phase 1: CIs para ULB ─────────────────────────────────────────────
print("\n── Fase 1 — ULB Wilson 95 % CI ──────────────────────────────────")
# Confusion matrix base: TN=56647, FP=4, FN=22, TP=73
p1_tp, p1_fp, p1_fn = 73, 4, 22
n_prec = p1_tp + p1_fp  # 77
n_rec  = p1_tp + p1_fn  # 95
p_prec = p1_tp / n_prec
p_rec  = p1_tp / n_rec
lo_p, hi_p = wilson_ci(p_prec, n_prec)
lo_r, hi_r = wilson_ci(p_rec,  n_rec)
print(f"  Frauds in test (Phase 1): {n_rec}  vs  {TOTAL_FRAUD:,} (Phase 2)")
print(f"  Precision: {p_prec:.4f}  95% CI [{lo_p:.4f}, {hi_p:.4f}]  width={hi_p-lo_p:.4f}")
print(f"  Recall:    {p_rec:.4f}  95% CI [{lo_r:.4f}, {hi_r:.4f}]  width={hi_r-lo_r:.4f}")

# Phase 2 best model CI widths for comparison
tp2 = int(TOTAL_FRAUD * 0.953)
fp2 = 18
fn2 = TOTAL_FRAUD - tp2
n2_prec = tp2 + fp2
n2_rec  = TOTAL_FRAUD
lo2_p, hi2_p = wilson_ci(tp2/n2_prec, n2_prec)
lo2_r, hi2_r = wilson_ci(tp2/n2_rec,  n2_rec)
print(f"\n  Optuna-precision (Phase 2) for comparison:")
print(f"  Precision: {tp2/n2_prec:.4f}  95% CI [{lo2_p:.4f}, {hi2_p:.4f}]  width={hi2_p-lo2_p:.4f}")
print(f"  Recall:    {tp2/n2_rec:.4f}  95% CI [{lo2_r:.4f}, {hi2_r:.4f}]  width={hi2_r-lo2_r:.4f}")

print("\nCálculo completado.")
