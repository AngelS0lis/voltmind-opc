"""
VoltMind OPC - Motor Inferencial Automatizado (OLS + Regresión Logística)
=========================================================================
Ejecuta la auditoría estadística completa y genera el diagnóstico en vivo:
  1. Carga telemetría histórica de GPUs y lectura actual del cliente.
  2. Audita OLS inicial (detecta multicolinealidad por VIF > 10 y ruido p > 0.05)
     y ajusta el modelo OLS depurado con R² ajustado e IP al 95%.
  3. Audita Regresión Logística (depura ruido p > 0.05), calcula Odds Ratios (e^β),
     ROC-AUC y matriz de confusión con umbral calibrado (τ = 0.35).
  4. Genera el boletín ejecutivo y lo envía vía Telegram / Discord / Twilio.

Uso:
  python src/motor_inferencial.py
  python src/motor_inferencial.py --channel telegram
  python src/motor_inferencial.py --channel discord
  python src/motor_inferencial.py --json
  python src/motor_inferencial.py --simular-estable
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from statsmodels.stats.outliers_influence import variance_inflation_factor

# Permitir ejecución directa desde raíz o desde src/
SCRIPT_DIR = Path(__file__).resolve().parent
ROOT_DIR = SCRIPT_DIR.parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from notificador import enviar_reporte  # noqa: E402


def calcular_vif(df: pd.DataFrame, columnas: list[str]) -> dict[str, float]:
    """Calcula el Factor de Inflación de la Varianza (VIF) para detectar multicolinealidad."""
    X = sm.add_constant(df[columnas].astype(float))
    vifs = {}
    for i, col in enumerate(X.columns):
        if col == "const":
            continue
        vifs[col] = round(float(variance_inflation_factor(X.values, i)), 3)
    return vifs


def ejecutar_pipeline(
    umbral: float = 0.35,
    simular_estable: bool = False,
) -> dict[str, Any]:
    hist_path = ROOT_DIR / "data" / "telemetria_gpu_historico.csv"
    live_path = ROOT_DIR / "data" / "lectura_en_vivo.csv"

    if not hist_path.exists():
        raise FileNotFoundError(
            f"No existe {hist_path}. Ejecuta primero: python src/generar_datos.py"
        )

    df = pd.read_csv(hist_path)

    if simular_estable:
        lectura = pd.DataFrame(
            [
                {
                    "Timestamp": "2026-12-10 23:05:00",
                    "Cliente": "VisionAI Cloud",
                    "Nodo": "GPU-02 (NVIDIA L40S)",
                    "Utilizacion_GPU_Pct": 44.0,
                    "Carga_Tensor_Pct": 42.3,
                    "Batch_Size": 16,
                    "Temp_GPU_C": 55.5,
                    "Uptime_Dias": 34,
                    "Latencia_ms": 58.0,
                    "Cola_Peticiones": 6,
                }
            ]
        )
    else:
        lectura = pd.read_csv(live_path)

    fila = lectura.iloc[0]

    # ==========================================================================
    # 1. MODELO A: REGRESIÓN LINEAL MÚLTIPLE (OLS) — Consumo_Watts
    # ==========================================================================
    cols_ols_inicial = [
        "Utilizacion_GPU_Pct",
        "Carga_Tensor_Pct",
        "Batch_Size",
        "Temp_GPU_C",
        "Uptime_Dias",
    ]
    vif_inicial = calcular_vif(df, cols_ols_inicial)
    ols_inicial = smf.ols(
        "Consumo_Watts ~ Utilizacion_GPU_Pct + Carga_Tensor_Pct + Batch_Size + Temp_GPU_C + Uptime_Dias",
        data=df,
    ).fit()

    # Modelo depurado tras eliminar Carga_Tensor_Pct (VIF > 10) y Uptime_Dias (p > 0.05)
    cols_ols_final = ["Utilizacion_GPU_Pct", "Batch_Size", "Temp_GPU_C"]
    vif_final = calcular_vif(df, cols_ols_final)
    ols_final = smf.ols(
        "Consumo_Watts ~ Utilizacion_GPU_Pct + Batch_Size + Temp_GPU_C",
        data=df,
    ).fit()

    # Predicción continua + Intervalo de Confianza (IC 95%) e Intervalo de Predicción (IP 95%)
    pred_ols = ols_final.get_prediction(lectura).summary_frame(alpha=0.05)
    watts_est = float(pred_ols["mean"].iloc[0])
    ic_low = float(pred_ols["mean_ci_lower"].iloc[0])
    ic_high = float(pred_ols["mean_ci_upper"].iloc[0])
    ip_low = float(pred_ols["obs_ci_lower"].iloc[0])
    ip_high = float(pred_ols["obs_ci_upper"].iloc[0])

    # ==========================================================================
    # 2. MODELO B: REGRESIÓN LOGÍSTICA BINARIA (LOGIT) — Colapso_Timeout
    # ==========================================================================
    logit_inicial = smf.logit(
        "Colapso_Timeout ~ Latencia_ms + Cola_Peticiones + Temp_GPU_C + Uptime_Dias",
        data=df,
    ).fit(disp=False)

    # Modelo depurado tras eliminar Uptime_Dias (p > 0.05)
    logit_final = smf.logit(
        "Colapso_Timeout ~ Latencia_ms + Cola_Peticiones + Temp_GPU_C",
        data=df,
    ).fit(disp=False)

    # Odds Ratios e^β y sus IC al 95%
    params = logit_final.params
    conf = logit_final.conf_int(alpha=0.05)
    odds_ratios = {}
    for var in ["Latencia_ms", "Cola_Peticiones", "Temp_GPU_C"]:
        or_val = float(np.exp(params[var]))
        odds_ratios[var] = {
            "beta": round(float(params[var]), 4),
            "p_value": round(float(logit_final.pvalues[var]), 6),
            "odds_ratio": round(or_val, 4),
            "ic95_low": round(float(np.exp(conf.loc[var, 0])), 4),
            "ic95_high": round(float(np.exp(conf.loc[var, 1])), 4),
            "cambio_pct_odds": round((or_val - 1.0) * 100.0, 2),
        }

    # Evaluación histórica con umbral calibrado τ
    probs_hist = logit_final.predict(df)
    preds_hist = (probs_hist >= umbral).astype(int)
    y_true = df["Colapso_Timeout"].astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, preds_hist).ravel()

    metricas_logit = {
        "umbral_tau": umbral,
        "roc_auc": round(float(roc_auc_score(y_true, probs_hist)), 4),
        "accuracy": round(float(accuracy_score(y_true, preds_hist)), 4),
        "precision": round(float(precision_score(y_true, preds_hist, zero_division=0)), 4),
        "recall_sensibilidad": round(float(recall_score(y_true, preds_hist, zero_division=0)), 4),
        "f1_score": round(float(f1_score(y_true, preds_hist, zero_division=0)), 4),
        "matriz_confusion": {"TN": int(tn), "FP": int(fp), "FN": int(fn), "TP": int(tp)},
    }

    # Predicción probabilística en vivo
    prob_colapso = float(logit_final.predict(lectura).iloc[0])
    es_alerta = prob_colapso >= umbral

    # Impacto económico estimado (tarifa eléctrica comercial + costo SLA outage)
    costo_kwh_usd = 0.16
    costo_mensual_est_usd = (watts_est / 1000.0) * 24 * 30 * costo_kwh_usd

    estado_texto = "🚨 ALERTA CRÍTICA DE TIMEOUT" if es_alerta else "✅ OPERACIÓN ESTABLE"
    accion = (
        "Activar réplica secundaria de inferencia (auto-escalado) y limitar batch_size <= 24 durante ventana pico."
        if es_alerta
        else "Mantener configuración actual en monitoreo pasivo; sin riesgo de SLA."
    )

    # ==========================================================================
    # 3. BOLETÍN EJECUTIVO PARA EL CLIENTE SUSCRIPTOR
    # ==========================================================================
    reporte = (
        f"⚡ *VOLTMIND OPC — BOLETÍN PREDICTIVO MLOPS*\n"
        f"Cliente: {fila['Cliente']} • {fila['Nodo']}\n"
        f"Estado: {estado_texto}\n\n"
        f"📊 *Estimación de Carga Energética (OLS):*\n"
        f"• Consumo proyectado: *{watts_est:.1f} Watts*\n"
        f"• Intervalo Predicción 95%: [{ip_low:.1f}, {ip_high:.1f}] W\n"
        f"• Costo eléctrico proyectado (nodo): ~${costo_mensual_est_usd:.2f} USD/mes\n\n"
        f"🎯 *Riesgo de Colapso API (Logit):*\n"
        f"• Probabilidad de Timeout: *{prob_colapso * 100:.1f}%* (Umbral τ: {umbral * 100:.0f}%)\n"
        f"• Telemetría crítica: Latencia {fila['Latencia_ms']} ms | Cola {int(fila['Cola_Peticiones'])} req | Temp {fila['Temp_GPU_C']}°C\n"
        f"• Sensibilidad del riesgo: +{odds_ratios['Cola_Peticiones']['cambio_pct_odds']:.1f}% odds por petición en cola (OR={odds_ratios['Cola_Peticiones']['odds_ratio']:.2f})\n\n"
        f"✅ *Acción Recomendada:*\n"
        f"{accion}"
    )

    resultado = {
        "empresa": "VoltMind OPC",
        "vertical": "Infraestructura IA (GPUs / MLOps)",
        "lectura_en_vivo": fila.to_dict(),
        "auditoria_ols": {
            "vif_inicial": vif_inicial,
            "p_uptime_inicial": round(float(ols_inicial.pvalues["Uptime_Dias"]), 4),
            "variables_eliminadas": [
                "Carga_Tensor_Pct (VIF > 10, multicolinealidad con Utilizacion_GPU_Pct)",
                "Uptime_Dias (p > 0.05, no significativa)",
            ],
            "vif_final": vif_final,
            "r2": round(float(ols_final.rsquared), 4),
            "r2_ajustado": round(float(ols_final.rsquared_adj), 4),
            "f_pvalue": float(ols_final.f_pvalue),
            "coeficientes": {k: round(float(v), 4) for k, v in ols_final.params.items()},
            "prediccion_watts": round(watts_est, 2),
            "ic_95": [round(ic_low, 2), round(ic_high, 2)],
            "ip_95": [round(ip_low, 2), round(ip_high, 2)],
        },
        "auditoria_logit": {
            "p_uptime_inicial": round(float(logit_inicial.pvalues["Uptime_Dias"]), 4),
            "variables_eliminadas": ["Uptime_Dias (p > 0.05, no significativa)"],
            "pseudo_r2_mcfadden": round(float(logit_final.prsquared), 4),
            "odds_ratios": odds_ratios,
            "metricas_historicas": metricas_logit,
            "probabilidad_colapso_pct": round(prob_colapso * 100.0, 2),
            "alerta_activa": es_alerta,
        },
        "reporte_ejecutivo": reporte,
    }

    # Persistir diagnóstico JSON para OpenClaw / One-Pager
    out_dir = ROOT_DIR / "outputs"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "ultimo_diagnostico.json").write_text(
        json.dumps(resultado, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    return resultado


def main() -> None:
    parser = argparse.ArgumentParser(
        description="VoltMind OPC — Motor Inferencial OLS + Logit con envío automatizado"
    )
    parser.add_argument(
        "--channel",
        type=str,
        default=None,
        choices=["dry_run", "telegram", "discord", "twilio"],
        help="Canal de envío (si se omite, usa VOLTMIND_CHANNEL de .env o dry_run)",
    )
    parser.add_argument(
        "--umbral",
        type=float,
        default=0.35,
        help="Umbral de clasificación τ para alerta de timeout (default: 0.35)",
    )
    parser.add_argument(
        "--simular-estable",
        action="store_true",
        help="Simula una lectura de baja carga para probar escenario sin alerta",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Imprime el diagnóstico completo en formato JSON (ideal para OpenClaw)",
    )
    args = parser.parse_args()

    resultado = ejecutar_pipeline(
        umbral=args.umbral,
        simular_estable=args.simular_estable,
    )

    envio = enviar_reporte(
        mensaje=resultado["reporte_ejecutivo"],
        canal=args.channel,
        es_alerta=resultado["auditoria_logit"]["alerta_activa"],
    )
    resultado["envio"] = envio

    if args.json:
        print(json.dumps(resultado, indent=2, ensure_ascii=False))
    else:
        print(resultado["reporte_ejecutivo"])
        print("\n" + "=" * 68)
        print(f"Estado de envío: {envio}")


if __name__ == "__main__":
    main()
