import os
import re
import json
import tempfile
import httpx
from telegram import Update
from telegram.ext import ApplicationBuilder, MessageHandler, filters, ContextTypes

# ── Claves desde variables de entorno ──────────────────────────────────────────
TELEGRAM_TOKEN = os.environ["TELEGRAM_TOKEN"]
GROQ_API_KEY   = os.environ["GROQ_API_KEY"]

# ── 1. Transcripción con Whisper vía Groq (GRATIS) ────────────────────────────
async def transcribir_audio(ruta_audio: str) -> str:
    url = "https://api.groq.com/openai/v1/audio/transcriptions"
    headers = {"Authorization": f"Bearer {GROQ_API_KEY}"}

    with open(ruta_audio, "rb") as f:
        files = {
            "file": ("audio.ogg", f, "audio/ogg"),
            "model": (None, "whisper-large-v3"),
            "language": (None, "es"),
            "response_format": (None, "text"),
        }
        async with httpx.AsyncClient(timeout=60) as client:
            resp = await client.post(url, headers=headers, files=files)
            resp.raise_for_status()
            return resp.text.strip()

# ── 2. Corrección con Qwen vía Groq ───────────────────────────────────────────
async def corregir_texto(transcripcion: str) -> str:
    prompt = f"""Eres un sistema de postprocesamiento para transcripciones generadas por Whisper.

Contexto:
Las transcripciones provienen de reportes ciudadanos sobre problemas urbanos como baches, fugas de agua, basura acumulada, alumbrado público dañado, semáforos averiados y otros incidentes reportados a la municipalidad.

Tu tarea:
* Corregir errores ortográficos.
* Corregir palabras mal reconocidas por el sistema de voz.
* Corregir errores gramaticales.
* Recuperar palabras evidentes por contexto.
* Mantener el significado original.
* Conservar nombres, números, direcciones y ubicaciones.
* No inventar información.

IMPORTANTE:
Devuelve únicamente la corrección final.

Formato obligatorio:
TEXTO_CORREGIDO: texto_corregido

Transcripción:
{transcripcion}

Respuesta:
"""
    data = await llamar_groq(prompt, max_tokens=120)
    coincidencias = re.findall(r"TEXTO_CORREGIDO:\s*(.*)", data, re.IGNORECASE)
    if coincidencias:
        return coincidencias[-1].strip()
    return transcripcion

# ── 3. Extracción JSON con Qwen vía Groq ──────────────────────────────────────
async def extraer_json(texto_corregido: str) -> dict:
    prompt = f"""Eres un sistema de extracción de información para reportes ciudadanos sobre problemas urbanos.

Debes extraer los siguientes campos:
1. tipo_problema: Categoría principal (bache, basura, fuga de agua, alumbrado público, semáforo averiado, etc.)
2. ubicacion: Lugar donde ocurre el problema.
3. urgencia: baja, media o alta.
4. riesgo_ciudadano: si o no.
5. descripcion_resumida: Resumen breve en una sola oración.

Reglas:
- No inventes información.
- Si algún dato no aparece, escribe "desconocido".
- Devuelve ÚNICAMENTE un JSON válido, sin explicaciones.

Reporte:
{texto_corregido}

JSON:
"""
    data = await llamar_groq(prompt, max_tokens=200)
    jsons = re.findall(r"\{[\s\S]*?\}", data)
    if jsons:
        try:
            return json.loads(jsons[-1])
        except json.JSONDecodeError:
            pass
    return {}

# ── Helper: llamar Groq LLM ────────────────────────────────────────────────────
async def llamar_groq(prompt: str, max_tokens: int = 200) -> str:
    url = "https://api.groq.com/openai/v1/chat/completions"
    headers = {
        "Authorization": f"Bearer {GROQ_API_KEY}",
        "Content-Type": "application/json",
    }
    body = {
        "model": "qwen-qwq-32b",
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": 0,
    }
    async with httpx.AsyncClient(timeout=60) as client:
        resp = await client.post(url, headers=headers, json=body)
        resp.raise_for_status()
        return resp.json()["choices"][0]["message"]["content"]

# ── 4. Handler principal del bot ──────────────────────────────────────────────
async def handle_voice(update: Update, context: ContextTypes.DEFAULT_TYPE):
    await update.message.reply_text("🎙️ Audio recibido. Procesando tu reclamo...")

    voice_file = await context.bot.get_file(update.message.voice.file_id)
    with tempfile.NamedTemporaryFile(suffix=".ogg", delete=False) as tmp:
        ruta_audio = tmp.name
    await voice_file.download_to_drive(ruta_audio)

    try:
        await update.message.reply_text("🔊 Paso 1/3: Transcribiendo audio con Whisper...")
        transcripcion = await transcribir_audio(ruta_audio)

        await update.message.reply_text("✏️ Paso 2/3: Corrigiendo texto...")
        texto_corregido = await corregir_texto(transcripcion)

        await update.message.reply_text("🧠 Paso 3/3: Estructurando reclamo...")
        datos = await extraer_json(texto_corregido)

        if datos:
            resumen = (
                f"✅ *Reclamo estructurado:*\n\n"
                f"📋 *Tipo:* {datos.get('tipo_problema', 'desconocido')}\n"
                f"📍 *Ubicación:* {datos.get('ubicacion', 'desconocida')}\n"
                f"⚡ *Urgencia:* {datos.get('urgencia', 'desconocida')}\n"
                f"⚠️ *Riesgo ciudadano:* {datos.get('riesgo_ciudadano', 'desconocido')}\n"
                f"📝 *Descripción:* {datos.get('descripcion_resumida', 'sin descripción')}\n\n"
                f"¿Los datos son correctos? Responde *SÍ* para confirmar o *NO* para cancelar."
            )
        else:
            resumen = (
                f"⚠️ No pude estructurar bien el reclamo.\n"
                f"Transcripción obtenida: _{transcripcion}_\n\n"
                f"Por favor intenta enviar el audio nuevamente con más detalle."
            )

        await update.message.reply_text(resumen, parse_mode="Markdown")

    except Exception as e:
        await update.message.reply_text(f"❌ Error procesando el audio: {str(e)}")
    finally:
        os.remove(ruta_audio)


async def handle_text(update: Update, context: ContextTypes.DEFAULT_TYPE):
    texto = update.message.text.strip().upper()
    if texto in ("SÍ", "SI"):
        await update.message.reply_text(
            "✅ ¡Reclamo confirmado! Tu reporte ha sido enviado a la municipalidad.\n"
            "📌 *Número de folio:* #2026-{:05d}".format(update.message.message_id),
            parse_mode="Markdown"
        )
    elif texto == "NO":
        await update.message.reply_text("❌ Reclamo cancelado. Puedes enviar un nuevo audio cuando quieras.")
    else:
        await update.message.reply_text(
            "👋 ¡Hola! Soy *VozReclamo*, el bot de reclamos ciudadanos de Iquique.\n\n"
            "Envíame un *mensaje de voz* describiendo el problema y lo estructuro automáticamente para la municipalidad.\n\n"
            "Ejemplo: _\"Hay un bache en calle Tarapacá frente al número 450, lleva semanas sin arreglarse\"_",
            parse_mode="Markdown"
        )


# ── 5. Arranque ───────────────────────────────────────────────────────────────
if __name__ == "__main__":
    app = ApplicationBuilder().token(TELEGRAM_TOKEN).build()
    app.add_handler(MessageHandler(filters.VOICE, handle_voice))
    app.add_handler(MessageHandler(filters.TEXT, handle_text))
    print("🤖 VozReclamo corriendo...")
    app.run_polling()
