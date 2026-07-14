# tts_server.py — vllm-omni proxy version

import io, logging

import httpx

import soundfile as sf

from fastapi import FastAPI, HTTPException

from fastapi.middleware.cors import CORSMiddleware

from fastapi.responses import StreamingResponse, JSONResponse

from pydantic import BaseModel

import numpy as np

from scipy.io import wavfile

from transformers import AutoProcessor

from transformers import Qwen2_5OmniForConditionalGeneration

import soundfile as sf

import tempfile 

logging.basicConfig(level=logging.INFO)

logger = logging.getLogger("tts_server")

VLLM_OMNI_URL = "http://127.0.0.1:8010/v1"

TTS_MODEL = "/home/dlpda/TTS/mom_v2.0/Qwen3-TTS-12Hz-1.7B-CustomVoice"

TTS_VOICE = "serena"      # Female — fallback/default voice

# ── NEW: Indian English / Hindi voice routing ───────────────────────────────
# Maps the UI's voice_id selection -> the actual voice name the loaded
# Qwen3-TTS-12Hz-1.7B-CustomVoice checkpoint understands.
# "serena" is the one confirmed working value from the original setup.
# Replace the three TODO_* placeholders with the real voice IDs your model
# exposes (check the model's voice list / config, or vllm-omni's /v1/models
# or /v1/audio/voices endpoint if available). Nothing else needs to change —
# this is pure routing, it does not load any extra model or use extra VRAM.
VOICE_MAP = {
    "en-IN-female": "serena",                    # confirmed existing default
    "en-IN-male":   "TODO_male_en_in_voice_id",   # replace with real voice id
    "hi-IN-female": "TODO_female_hi_in_voice_id", # replace with real voice id
    "hi-IN-male":   "TODO_male_hi_in_voice_id",   # replace with real voice id
}

app = FastAPI(title="Voxtral TTS Server")

app.add_middleware(CORSMiddleware, allow_origins=["*"],

    allow_credentials=True, allow_methods=["*"], allow_headers=["*"])

class SpeakRequest(BaseModel):

    text: str

    voice_id: str = "en-IN-female"   # NEW — UI selection: en-IN/hi-IN x female/male

    play_speaker: bool = True

    return_audio: bool = True

@app.get("/health")

async def health():

    try:

        async with httpx.AsyncClient(timeout=5.0) as client:

            r = await client.get(f"{VLLM_OMNI_URL}/models")

            return {"status": "ok", "engine": "vllm-omni", "code": r.status_code}

    except Exception as e:

        return {"status": "error", "detail": str(e)}

@app.post("/speak")

async def speak(req: SpeakRequest):

    text = req.text.strip()

    if not text:

        raise HTTPException(status_code=400, detail="text required")

    # NEW: resolve the UI voice_id (e.g. "hi-IN-male") to the actual
    # model voice name; fall back to the original default if unknown.
    resolved_voice = VOICE_MAP.get(req.voice_id, TTS_VOICE)

    logger.info(f"TTS voice_id='{req.voice_id}' -> resolved voice='{resolved_voice}'")

    payload = {

    "model": TTS_MODEL,

    "input": text,

    "voice": resolved_voice,

    "response_format": "wav",

}

    try:

        async with httpx.AsyncClient(timeout=120.0) as client:

            response = await client.post(

                f"{VLLM_OMNI_URL}/audio/speech",

                json=payload

            )

            response.raise_for_status()

        logger.info(f"TTS generated for {len(text)} chars (voice={resolved_voice})")

        return StreamingResponse(

            io.BytesIO(response.content),

            media_type="audio/wav",

            headers={"Content-Disposition": "inline; filename=tts.wav"}

        )

    except httpx.HTTPStatusError as e:

        logger.error(f"vllm-omni error: {e.response.text}")

        raise HTTPException(status_code=502, detail=f"TTS engine error: {e.response.text}")

    except httpx.ConnectError:

        raise HTTPException(status_code=503,

            detail="vllm-omni not running. Start: vllm serve /home/dlpda/TTS/Voxtral-4B-TTS --omni --port 8010")

    except Exception as e:

        logger.error(f"TTS error: {e}")

        raise HTTPException(status_code=500, detail=str(e))

@app.post("/stop")

async def stop():

    return JSONResponse({"status": "stopped"})

if __name__ == "__main__":

    import uvicorn

    print("=" * 70)

    print("  Voxtral TTS Server (vllm-omni proxy)")

    print(f"  This server  → http://127.0.0.1:8007")

    print(f"  vllm-omni    → {VLLM_OMNI_URL}")

    print(f"  Voice map    → {list(VOICE_MAP.keys())}")

    print("=" * 70)

    uvicorn.run(app, host="127.0.0.1", port=8007)