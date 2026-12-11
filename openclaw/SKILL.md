---
name: voltmind-opc-monitor
description: Ejecuta el motor de estadística inferencial (OLS + Logit) de VoltMind OPC sobre telemetría de GPUs, genera el diagnóstico predictivo de consumo eléctrico y riesgo de timeout, y envía el boletín ejecutivo al cliente suscriptor.
---

# Skill OpenClaw: VoltMind OPC — Monitor Predictivo de Infraestructura GPU

## Cuándo usar esta skill
Activa esta skill cuando el usuario o un cron programado solicite:
- "Ejecuta el diagnóstico de VoltMind OPC"
- "Revisa el estado del nodo GPU-02"
- "Envía el reporte predictivo de hoy al cliente"
- Ejecución programada (cada hora o al inicio de la ventana pico de inferencia).

## Procedimiento de Ejecución

1. **Ejecutar el motor inferencial en Python** solicitando salida JSON estructurada:
   ```powershell
   python C:\Users\angel\.gemini\antigravity\scratch\voltmind-opc\src\motor_inferencial.py --channel telegram --json
   ```
   - Para simular un escenario estable (sin alerta) durante pruebas:
     ```powershell
     python C:\Users\angel\.gemini\antigravity\scratch\voltmind-opc\src\motor_inferencial.py --channel telegram --simular-estable --json
     ```
   - Para forzar otro canal (`telegram`, `discord`, `twilio` o `dry_run`):
     ```powershell
     python C:\Users\angel\.gemini\antigravity\scratch\voltmind-opc\src\motor_inferencial.py --channel dry_run --json
     ```

2. **Auditar el resultado devuelto en JSON**:
   - Verifica `auditoria_ols.r2_ajustado`, `auditoria_ols.prediccion_watts` e `auditoria_ols.ip_95`.
   - Verifica `auditoria_logit.probabilidad_colapso_pct`, `auditoria_logit.alerta_activa` y los `odds_ratios`.
   - Confirma que `envio.ok == true`.

3. **Respuesta Ejecutiva al Operador / Cliente**:
   - Presenta el texto de `reporte_ejecutivo` sin alterar los valores numéricos.
   - Si `auditoria_logit.alerta_activa` es `true`, enfatiza la acción preventiva de auto-escalado y el ahorro frente al costo de caída de SLA.
