"""
Utilidad rápida para obtener tu TELEGRAM_CHAT_ID usando el token guardado en .env.
Antes de correrlo, abre tu bot en Telegram y envíale cualquier mensaje (ej. "hola").
"""

import os
from pathlib import Path
import requests
from dotenv import load_dotenv


def main() -> None:
    root = Path(__file__).resolve().parent.parent
    load_dotenv(root / ".env")
    token = os.getenv("TELEGRAM_BOT_TOKEN", "").strip()
    if not token:
        print("Error: TELEGRAM_BOT_TOKEN está vacío en .env")
        return

    resp = requests.get(f"https://api.telegram.org/bot{token}/getUpdates", timeout=15)
    resp.raise_for_status()
    data = resp.json()
    results = data.get("result", [])

    if not results:
        print("No hay mensajes recientes.")
        print("Abre tu bot en Telegram, presiona Iniciar (Start), envíale 'hola' y vuelve a correr este script.")
        return

    chats = {}
    for item in results:
        msg = item.get("message") or item.get("channel_post") or {}
        chat = msg.get("chat")
        if chat and "id" in chat:
            chats[chat["id"]] = chat.get("first_name") or chat.get("username") or chat.get("title") or "Chat"

    if not chats:
        print("Se encontraron eventos pero sin chat.id. Envíale un mensaje de texto 'hola' a tu bot y reintenta.")
        return

    print("Chats encontrados:")
    for cid, nombre in chats.items():
        print(f"  TELEGRAM_CHAT_ID={cid}   (Nombre: {nombre})")


if __name__ == "__main__":
    main()
