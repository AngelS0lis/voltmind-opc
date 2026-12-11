# 🎤 Guion de Pitch & Demo Day — VoltMind OPC (5 minutos)

> **Distribución del tiempo:** 3 min Pitch + Demo en Vivo | 2 min Preguntas Estadísticas del Docente

---

## 1. Pitch Comercial y Estadístico (2 minutos)

### Gancho del problema (30 seg)
> "Hola, soy fundador de **VoltMind OPC**, una *One-Person Company* de analítica predictiva para startups de IA que operan GPUs en producción.
> Cuando una API de inferencia sufre un *timeout* en hora pico, la empresa pierde contratos y SLA (~$450 USD por incidente). Pero sobredimensionar GPUs todo el día desperdicia miles de dólares en energía. VoltMind resuelve ambos problemas con dos modelos de estadística inferencial 100% auditados y automatizados."

### Rigor Estadístico (1 min)
> "Nuestro motor en Python procesa 240 horas de telemetría de un nodo NVIDIA L40S y ejecuta dos modelos depurados:
> 1. **Regresión Lineal Múltiple (OLS)** para proyectar `Consumo_Watts`: durante la auditoría detectamos y eliminamos `Carga_Tensor_Pct` por multicolinealidad severa (**VIF > 10** con `Utilizacion_GPU_Pct`) y `Uptime_Dias` por no ser estadísticamente significativa (**p > 0.05**). El modelo final conserva 3 variables con **VIF < 5** y un **$R^2$ ajustado superior al 96%**, entregando un **Intervalo de Predicción al 95%** para el gasto energético.
> 2. **Regresión Logística (Logit)** para predecir la probabilidad de `Colapso_Timeout`: eliminamos `Uptime_Dias` y nos quedamos con `Latencia_ms`, `Cola_Peticiones` y `Temp_GPU_C`, obteniendo **Odds Ratios ($e^{\beta_j}$)** directamente accionables para el equipo de MLOps. Calibramos el umbral de alerta en **$\tau = 0.35$** en lugar de 0.50 porque un Falso Negativo (caída del servicio) cuesta ~100 veces más que un Falso Positivo (prender una réplica preventiva 1 hora)."

### Arquitectura Agéntica (30 seg)
> "Todo corre sin intervención humana: el agente **OpenClaw** dispara nuestro script en Python por cron o bajo demanda, audita la lectura en vivo y envía el boletín ejecutivo directo al celular del CTO mediante **Telegram Bot API**."

---

## 2. Demo en Vivo (1 minuto)

1. Abre la terminal (o tu chat con **OpenClaw**) y ejecuta el disparo en vivo:
   ```bash
   python src/motor_inferencial.py --channel telegram
   ```
2. Muestra en pantalla o en tu teléfono el **boletín recién recibido** con la alerta de timeout, el IP 95% de consumo en Watts y la acción recomendada.
3. *(Opcional si sobran 15 seg)* Ejecuta con `--simular-estable` para demostrar que cuando la carga baja, el modelo cambia automáticamente a `✅ OPERACIÓN ESTABLE`.

---

## 3. Banco de Respuestas Rápidas para Preguntas del Docente (2 minutos)

| Pregunta probable del docente | Respuesta sólida y concisa |
| :--- | :--- |
| **¿Por qué eliminaste `Carga_Tensor_Pct` si tenía buena correlación con `Consumo_Watts`?** | Porque presentaba multicolinealidad severa con `Utilizacion_GPU_Pct` (**VIF > 10**). La multicolinealidad infla el error estándar de los coeficientes $\beta$, vuelve inestables los signos y puede distorsionar los $p$-valores aunque el $R^2$ parezca alto. Al eliminarla, todos los VIF bajan a niveles saludables (< 5) sin perder poder predictivo. |
| **¿Por qué reportas $R^2$ ajustado y no solo $R^2$?** | Porque el $R^2$ ordinario siempre sube o se mantiene al agregar cualquier variable (incluso ruido puro como `Uptime_Dias`). El **$R^2_{\text{adj}}$** penaliza los grados de libertad y nos confirma que el modelo depurado con 3 variables explica prácticamente la misma varianza de forma más parsimoniosa. |
| **¿Cuál es la diferencia entre el IC 95% y el IP 95% que muestras en el reporte?** | El **Intervalo de Confianza (IC 95%)** acota el consumo *promedio* esperado para muchas horas con esas características; el **Intervalo de Predicción (IP 95%)** acota el consumo de *una observación individual futura* (la hora actual), por eso es más ancho e incorpora la varianza del error aleatorio $\varepsilon$. Para operar un nodo en tiempo real, el cliente necesita el IP 95%. |
| **¿Cómo interpretas el Odds Ratio de `Cola_Peticiones`?** | Como $OR = e^{\beta} > 1$, por cada petición adicional en cola —manteniendo constantes la latencia y la temperatura— los *odds* (momios) de sufrir un timeout se multiplican por ese factor (es decir, aumentan en $(OR - 1) \times 100\%$). |
| **¿Por qué bajaste el umbral $\tau$ a 0.35 en vez de usar 0.50?** | Porque los errores son asimétricos en el negocio: un **Falso Negativo** (no alertar una caída real) cuesta ~$450 USD en penalizaciones de SLA y clientes perdidos, mientras que un **Falso Positivo** (encender una réplica preventiva) cuesta ~$4.50 USD/hora. Bajar $\tau$ a 0.35 aumenta el **Recall (Sensibilidad)** para atrapar casi todos los colapsos antes de que ocurran. |
