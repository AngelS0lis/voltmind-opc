"""
VoltMind OPC - Módulo de Entrega de Reportes (Telegram, Discord, Twilio)
========================================================================
Soporta:
  - telegram : Telegram Bot API (gratuito, recomendado)
  - discord  : Discord Incoming Webhook (gratuito, recomendado)
  - twilio   : Twilio WhatsApp Sandbox
  - dry_run  : Simulación local (imprime y guarda en outputs/ultimo_reporte.txt)
"""

from __future__ import annotations

import html
import os
import re
from pathlib import Path
from typing import Any

import requests
from dotenv import load_dotenv


def cargar_entorno() -> None:
    root = Path(__file__).resolve().parent.parent
    env_path = root / ".env"
    if env_path.exists():
        load_dotenv(env_path)


def enviar_telegram(mensaje: str) -> dict[str, Any]:
    token = os.getenv("TELEGRAM_BOT_TOKEN", "").strip()
    chat_id = os.getenv("TELEGRAM_CHAT_ID", "").strip()
    if not token or not chat_id:
        raise ValueError(
            "Faltan TELEGRAM_BOT_TOKEN o TELEGRAM_CHAT_ID en el archivo .env"
        )

    url = f"https://api.telegram.org/bot{token}/sendMessage"
    # Convertir *negrita* a HTML <b>negrita</b> escapando caracteres especiales (<, >, &)
    texto_html = html.escape(mensaje)
    texto_html = re.sub(r"\*(.+?)\*", r"<b>\1</b>", texto_html)
    payload = {
        "chat_id": chat_id,
        "text": texto_html,
        "parse_mode": "HTML",
    }
    resp = requests.post(url, json=payload, timeout=15)
    if not resp.ok:
        raise RuntimeError(f"Error Telegram ({resp.status_code}): {resp.text}")
    data = resp.json()
    return {
        "canal": "telegram",
        "ok": bool(data.get("ok")),
        "message_id": data.get("result", {}).get("message_id"),
    }


def enviar_discord(mensaje: str, es_alerta: bool = True) -> dict[str, Any]:
    webhook_url = os.getenv("DISCORD_WEBHOOK_URL", "").strip()
    if not webhook_url:
        raise ValueError("Falta DISCORD_WEBHOOK_URL en el archivo .env")

    # Discord usa **negrita** en lugar de *negrita*
    contenido_discord = mensaje.replace("*", "**")
    payload = {
        "username": "VoltMind OPC • Bot MLOps",
        "embeds": [
            {
                "title": "VoltMind OPC — Boletín Predictivo GPU",
                "description": contenido_discord,
                "color": 15158332 if es_alerta else 3066993,  # Rojo o Verde
                "footer": {"text": "Motor Estadístico OLS + Logit • Orquestado vía OpenClaw"},
            }
        ],
    }
    resp = requests.post(webhook_url, json=payload, timeout=15)
    resp.raise_for_status()
    return {"canal": "discord", "ok": True, "status_code": resp.status_code}


def enviar_twilio(mensaje: str) -> dict[str, Any]:
    try:
        from twilio.rest import Client
    except ImportError as exc:
        raise ImportError(
            "La librería 'twilio' no está instalada. Ejecuta: pip install twilio"
        ) from exc

    sid = os.getenv("TWILIO_ACCOUNT_SID", "").strip()
    token = os.getenv("TWILIO_AUTH_TOKEN", "").strip()
    from_wa = os.getenv("TWILIO_WHATSAPP_FROM", "whatsapp:+14155238886").strip()
    to_wa = os.getenv("TWILIO_WHATSAPP_TO", "").strip()

    if not sid or not token or not to_wa:
        raise ValueError(
            "Faltan TWILIO_ACCOUNT_SID, TWILIO_AUTH_TOKEN o TWILIO_WHATSAPP_TO en .env"
        )

    client = Client(sid, token)
    msg = client.messages.create(from_=from_wa, body=mensaje, to=to_wa)
    return {"canal": "twilio", "ok": True, "sid": msg.sid}


def enviar_reporte(
    mensaje: str,
    canal: str | None = None,
    es_alerta: bool = True,
) -> dict[str, Any]:
    """Envía el boletín ejecutivo por el canal seleccionado y guarda copia local."""
    cargar_entorno()
    canal_efectivo = (canal or os.getenv("VOLTMIND_CHANNEL", "dry_run")).strip().lower()

    root = Path(__file__).resolve().parent.parent
    out_dir = root / "outputs"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "ultimo_reporte.txt").write_text(mensaje, encoding="utf-8")

    if canal_efectivo == "dry_run":
        return {
            "canal": "dry_run",
            "ok": True,
            "archivo_guardado": str(out_dir / "ultimo_reporte.txt"),
        }
    if canal_efectivo == "telegram":
        return enviar_telegram(mensaje)
    if canal_efectivo == "discord":
        return enviar_discord(mensaje, es_alerta=es_alerta)
    if canal_efectivo == "twilio":
        return enviar_twilio(mensaje)

    raise ValueError(
        f"Canal no soportado: '{canal_efectivo}'. Usa: dry_run, telegram, discord o twilio."
    )
