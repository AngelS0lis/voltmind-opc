# ⚡ VoltMind OPC — Analítica Predictiva Automatizada para Infraestructura GPU

Proyecto Integrador Final de **Estadística Inferencial** (Ingeniería en Inteligencia Artificial — 3er Semestre).

**VoltMind OPC** es una *One-Person Company* (OPC) B2B de analítica predictiva para startups de IA y centros de cómputo con GPUs. Su pipeline automatizado ingesta telemetría operativa, ejecuta dos modelos estadísticos auditados en Python (**Regresión Lineal Múltiple OLS** + **Regresión Logística Binaria**), y envía boletines ejecutivos en tiempo real al teléfono del cliente mediante **OpenClaw + Telegram / Discord / Twilio**.

---

## 📁 Estructura del Proyecto

```text
voltmind-opc/
├── data/
│   ├── telemetria_gpu_historico.csv   # 240 lecturas horarias (datos históricos)
│   └── lectura_en_vivo.csv            # Lectura actual del nodo GPU-02
├── src/
│   ├── generar_datos.py               # Genera el dataset reproducible
│   ├── motor_inferencial.py           # Pipeline OLS + Logit + JSON + envío
│   └── notificador.py                 # Conectores Telegram, Discord, Twilio y dry_run
├── notebooks/
│   └── auditoria_estadistica_voltmind.ipynb  # Auditoría completa (VIF, p-valores, OR, ROC, matriz confusión)
├── openclaw/
│   ├── SKILL.md                       # Skill lista para cargar en OpenClaw
│   └── cron_ejemplo.json              # Programación automática horaria
├── docs/
│   ├── one_pager_voltmind_opc.html    # One-Pager ejecutivo (1 hoja lista para exportar a PDF)
│   └── guion_pitch_demo_day.md        # Guion de 5 min + preguntas estadísticas del docente
├── outputs/                           # Reportes generados (.txt, .json y gráficas)
├── .env.example                       # Plantilla de credenciales
└── requirements.txt                   # Dependencias de Python
```

---

## 🚀 Inicio Rápido (3 pasos)

### 1. Instalar dependencias
```powershell
pip install -r requirements.txt
```

### 2. Probar el motor inferencial en modo local (`dry_run`)
```powershell
python src/motor_inferencial.py
```
Para probar un escenario sin alerta (baja carga):
```powershell
python src/motor_inferencial.py --simular-estable
```
Para obtener salida JSON estructurada (ideal para OpenClaw):
```powershell
python src/motor_inferencial.py --json
```

### 3. Configurar Telegram Bot API (Canal Principal)
Abre el archivo `.env` (ya creado en la raíz del proyecto) y llena tus 2 datos de Telegram:

1. En Telegram busca a **`@BotFather`** → envía `/newbot` → ponle nombre (ej. `VoltMind OPC Bot`) y usuario terminado en `bot` (ej. `voltmind_opc_bot`) → copia el **HTTP API Token**.
2. Abre el chat con tu nuevo bot, presiona **Iniciar / Start** y envíale cualquier mensaje (ej. `hola`).
3. Abre en tu navegador `https://api.telegram.org/bot<TU_TOKEN>/getUpdates` y copia el número de `"chat":{"id": 123456789}`.
4. Pega `TELEGRAM_BOT_TOKEN` y `TELEGRAM_CHAT_ID` en `.env` y ejecuta:
   ```powershell
   python src/motor_inferencial.py
   ```

*(También se mantienen listos `--channel discord`, `--channel twilio` y `--channel dry_run` como respaldo).*

---

## 🤖 Integración con OpenClaw

1. Copia la carpeta `openclaw/SKILL.md` al directorio de skills de tu agente OpenClaw (por ejemplo `~/.openclaw/workspace/skills/voltmind-opc-monitor/SKILL.md`).
2. Asegúrate de que OpenClaw tenga acceso al directorio del proyecto `voltmind-opc`.
3. Pídele a tu agente OpenClaw:
   > *"Ejecuta el diagnóstico de VoltMind OPC y envía el reporte al cliente por Telegram."*
4. Para automatización periódica (sin intervención manual), usa la configuración de `openclaw/cron_ejemplo.json`.

---

## 📄 Exportar el One-Pager a PDF (1 sola hoja)

1. Abre `docs/one_pager_voltmind_opc.html` en Chrome o Edge.
2. Presiona **Ctrl + P** → Destino: **Guardar como PDF** → Activa **Gráficos de fondo** → Márgenes: **Ninguno / Mínimo** → Guardar como `OnePager_VoltMind_OPC.pdf`.
