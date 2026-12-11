"""
Genera el notebook notebooks/auditoria_estadistica_voltmind.ipynb
con toda la auditoría estadística paso a paso (OLS + VIF + Logit + Odds Ratios + Matriz de Confusión).
"""

from pathlib import Path
import nbformat as nbf


def crear_notebook() -> Path:
    nb = nbf.v4.new_notebook()
    nb.metadata["kernelspec"] = {
        "display_name": "Python 3",
        "language": "python",
        "name": "python3",
    }

    cells = [
        nbf.v4.new_markdown_cell(
            """# ⚡ VoltMind OPC — Auditoría Estadística Inferencial (OLS + Logit)

**Vertical:** Infraestructura IA (GPUs / MLOps)  
**Cliente Piloto:** VisionAI Cloud — Nodo `GPU-02 (NVIDIA L40S)`  
**Objetivo:** Construir y auditar dos modelos inferenciales rigurosos:
1. **Regresión Lineal Múltiple (OLS):** Predicción continua de `Consumo_Watts` con depuración por **VIF** y **$p$-valores**, reportando $R^2_{\\text{adj}}$ e **Intervalo de Predicción (IP 95%)**.
2. **Regresión Logística Binaria (Logit):** Probabilidad de `Colapso_Timeout = 1`, tabla de **Odds Ratios ($e^{\\beta_j}$)**, curva ROC-AUC y **Matriz de Confusión** calibrada con umbral $\\tau = 0.35$."""
        ),
        nbf.v4.new_code_cell(
            """import warnings
warnings.filterwarnings("ignore")

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import statsmodels.api as sm
import statsmodels.formula.api as smf
from statsmodels.stats.outliers_influence import variance_inflation_factor
from sklearn.metrics import (
    confusion_matrix,
    classification_report,
    roc_auc_score,
    roc_curve,
)

ROOT = Path("..").resolve()
df = pd.read_csv(ROOT / "data" / "telemetria_gpu_historico.csv")
lectura_vivo = pd.read_csv(ROOT / "data" / "lectura_en_vivo.csv")

print(f"Registros históricos cargados: {len(df)}")
print(f"Tasa histórica de Colapso_Timeout: {df['Colapso_Timeout'].mean()*100:.1f}%")
df.head()"""
        ),
        nbf.v4.new_markdown_cell(
            """## 1. Análisis Exploratorio de Datos (EDA)
Revisamos estadísticas descriptivas y la matriz de correlaciones para anticipar posibles problemas de multicolinealidad."""
        ),
        nbf.v4.new_code_cell(
            """cols_num = [
    "Utilizacion_GPU_Pct", "Carga_Tensor_Pct", "Batch_Size",
    "Temp_GPU_C", "Uptime_Dias", "Latencia_ms",
    "Cola_Peticiones", "Consumo_Watts", "Colapso_Timeout"
]
display(df[cols_num].describe().round(2))

corr = df[cols_num].corr().round(3)
display(corr[["Consumo_Watts", "Colapso_Timeout", "Utilizacion_GPU_Pct"]])"""
        ),
        nbf.v4.new_markdown_cell(
            """## 2. Modelo A — Regresión Lineal Múltiple (OLS): `Consumo_Watts`

### 2.1 Modelo Inicial (Todas las variables candidatas) y Auditoría VIF
Ajustamos el modelo completo e inspeccionamos tanto los **$p$-valores** como el **Factor de Inflación de la Varianza (VIF)**."""
        ),
        nbf.v4.new_code_cell(
            """def tabla_vif(data, cols):
    X = sm.add_constant(data[cols].astype(float))
    return pd.DataFrame({
        "Variable": [c for c in X.columns if c != "const"],
        "VIF": [variance_inflation_factor(X.values, i) for i, c in enumerate(X.columns) if c != "const"]
    }).sort_values("VIF", ascending=False)

cols_ols_inicial = ["Utilizacion_GPU_Pct", "Carga_Tensor_Pct", "Batch_Size", "Temp_GPU_C", "Uptime_Dias"]
ols_inicial = smf.ols(
    "Consumo_Watts ~ Utilizacion_GPU_Pct + Carga_Tensor_Pct + Batch_Size + Temp_GPU_C + Uptime_Dias",
    data=df
).fit()

print(ols_inicial.summary())
print("\\n--- Tabla VIF (Modelo Inicial) ---")
display(tabla_vif(df, cols_ols_inicial).round(3))"""
        ),
        nbf.v4.new_markdown_cell(
            """### 2.2 Depuración y Modelo OLS Final
- Se elimina **`Carga_Tensor_Pct`** por presentar **multicolinealidad severa (VIF > 10)** con `Utilizacion_GPU_Pct`.
- Se elimina **`Uptime_Dias`** por no ser estadísticamente significativa (**$p > 0.05$**).

Ajustamos el modelo parsimonioso final y verificamos que todos los VIF queden por debajo de 5 y todos los predictores sean significativos ($p < 0.001$)."""
        ),
        nbf.v4.new_code_cell(
            """cols_ols_final = ["Utilizacion_GPU_Pct", "Batch_Size", "Temp_GPU_C"]
ols_final = smf.ols(
    "Consumo_Watts ~ Utilizacion_GPU_Pct + Batch_Size + Temp_GPU_C",
    data=df
).fit()

print(ols_final.summary())
print("\\n--- Tabla VIF (Modelo Final Depurado) ---")
display(tabla_vif(df, cols_ols_final).round(3))
print(f"R² = {ols_final.rsquared:.4f} | R² ajustado = {ols_final.rsquared_adj:.4f}")"""
        ),
        nbf.v4.new_code_cell(
            """# Diagnóstico gráfico de residuos y Predicción en vivo con IC 95% e IP 95%
fig, axes = plt.subplots(1, 2, figsize=(11, 4))

axes[0].scatter(ols_final.fittedvalues, ols_final.resid, alpha=0.65, color="#4338ca")
axes[0].axhline(0, color="#e11d48", linestyle="--")
axes[0].set_title("Residuos vs Valores Ajustados (OLS)")
axes[0].set_xlabel("Consumo Ajustado (Watts)")
axes[0].set_ylabel("Residuo (Watts)")

axes[1].hist(ols_final.resid, bins=20, color="#059669", alpha=0.75, edgecolor="white")
axes[1].set_title("Distribución de Residuos (OLS)")
axes[1].set_xlabel("Residuo (Watts)")
axes[1].set_ylabel("Frecuencia")

plt.tight_layout()
out_dir = ROOT / "outputs"
out_dir.mkdir(exist_ok=True)
plt.savefig(out_dir / "diagnostico_ols.png", dpi=150)
plt.show()

pred_ols = ols_final.get_prediction(lectura_vivo).summary_frame(alpha=0.05)
display(pred_ols.round(2))"""
        ),
        nbf.v4.new_markdown_cell(
            """## 3. Modelo B — Regresión Logística Binaria (Logit): `Colapso_Timeout`

### 3.1 Modelo Inicial, Depuración y Tabla de Odds Ratios ($e^{\\beta_j}$)
Evaluamos `Latencia_ms`, `Cola_Peticiones`, `Temp_GPU_C` y `Uptime_Dias`. Depuramos `Uptime_Dias` ($p > 0.05$) y calculamos los **Odds Ratios** con sus intervalos de confianza al 95%."""
        ),
        nbf.v4.new_code_cell(
            """logit_inicial = smf.logit(
    "Colapso_Timeout ~ Latencia_ms + Cola_Peticiones + Temp_GPU_C + Uptime_Dias",
    data=df
).fit(disp=False)
print(f"p-valor Uptime_Dias en Logit inicial: {logit_inicial.pvalues['Uptime_Dias']:.4f} (se elimina)")

logit_final = smf.logit(
    "Colapso_Timeout ~ Latencia_ms + Cola_Peticiones + Temp_GPU_C",
    data=df
).fit(disp=False)
print(logit_final.summary())

conf = logit_final.conf_int(alpha=0.05)
or_df = pd.DataFrame({
    "Beta": logit_final.params,
    "p_valor": logit_final.pvalues,
    "Odds_Ratio": np.exp(logit_final.params),
    "IC95_Inf": np.exp(conf[0]),
    "IC95_Sup": np.exp(conf[1]),
    "Cambio_Odds_%": (np.exp(logit_final.params) - 1) * 100
}).drop(index="Intercept")

print("\\n--- Tabla de Odds Ratios (Modelo Logit Final) ---")
display(or_df.round(4))"""
        ),
        nbf.v4.new_markdown_cell(
            """### 3.2 Calibración del Umbral ($\\tau = 0.35$), Matriz de Confusión y Curva ROC

**Justificación de negocio del umbral $\\tau = 0.35$:**  
En MLOps el costo de los errores es altamente asimétrico:
- **Falso Negativo (FN):** No alertar un timeout real → caída de API y penalización SLA (~$450 USD por incidente).
- **Falso Positivo (FP):** Encender una réplica GPU preventiva 1 hora → ~$4.50 USD.

Reducir $\\tau$ de 0.50 a **0.35** incrementa la **Sensibilidad (Recall)** minimizando caídas no detectadas."""
        ),
        nbf.v4.new_code_cell(
            """umbral = 0.35
probs = logit_final.predict(df)
preds = (probs >= umbral).astype(int)
y_true = df["Colapso_Timeout"].astype(int)

cm = confusion_matrix(y_true, preds)
auc = roc_auc_score(y_true, probs)

print(f"ROC-AUC: {auc:.4f}")
print(f"Matriz de Confusión (umbral τ = {umbral}):\\n{cm}")
print("\\nReporte de Clasificación:")
print(classification_report(y_true, preds, target_names=["Estable (0)", "Timeout (1)"]))

fpr, tpr, _ = roc_curve(y_true, probs)
fig, axes = plt.subplots(1, 2, figsize=(11, 4))

axes[0].plot(fpr, tpr, color="#4338ca", lw=2, label=f"ROC (AUC = {auc:.3f})")
axes[0].plot([0, 1], [0, 1], color="gray", linestyle="--")
axes[0].set_title("Curva ROC — Modelo Logit")
axes[0].set_xlabel("Tasa de Falsos Positivos (FPR)")
axes[0].set_ylabel("Sensibilidad / Recall (TPR)")
axes[0].legend()

im = axes[1].imshow(cm, cmap="Blues")
axes[1].set_title(f"Matriz de Confusión (τ = {umbral})")
axes[1].set_xticks([0, 1], ["Pred: Estable", "Pred: Timeout"])
axes[1].set_yticks([0, 1], ["Real: Estable", "Real: Timeout"])
for i in range(2):
    for j in range(2):
        axes[1].text(j, i, str(cm[i, j]), ha="center", va="center",
                     color="white" if cm[i, j] > cm.max()/2 else "black", fontsize=14, fontweight="bold")

plt.tight_layout()
plt.savefig(out_dir / "diagnostico_logit.png", dpi=150)
plt.show()"""
        ),
        nbf.v4.new_markdown_cell(
            """## 4. Inferencia en Vivo sobre el Nodo del Cliente (`GPU-02`)"""
        ),
        nbf.v4.new_code_cell(
            """prob_vivo = float(logit_final.predict(lectura_vivo).iloc[0])
watts_vivo = float(pred_ols["mean"].iloc[0])
ip_low = float(pred_ols["obs_ci_lower"].iloc[0])
ip_high = float(pred_ols["obs_ci_upper"].iloc[0])

print(f"Consumo estimado (OLS): {watts_vivo:.1f} W | IP 95%: [{ip_low:.1f}, {ip_high:.1f}] W")
print(f"Probabilidad de Timeout (Logit): {prob_vivo*100:.1f}% (Umbral τ = {umbral*100:.0f}%)")
print("Decisión:", "🚨 ACTIVAR AUTO-ESCALADO" if prob_vivo >= umbral else "✅ OPERACIÓN ESTABLE")"""
        ),
    ]

    nb["cells"] = cells
    root = Path(__file__).resolve().parent.parent
    nb_dir = root / "notebooks"
    nb_dir.mkdir(parents=True, exist_ok=True)
    out_path = nb_dir / "auditoria_estadistica_voltmind.ipynb"
    nbf.write(nb, out_path)
    print(f"Notebook creado en: {out_path}")
    return out_path


if __name__ == "__main__":
    crear_notebook()
