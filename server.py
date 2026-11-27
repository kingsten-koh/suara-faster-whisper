from typing import Optional

from faster_whisper import WhisperModel
from fastapi import FastAPI, UploadFile, File, Form
from fastapi.middleware.cors import CORSMiddleware
import tempfile
import os

# Model path or size. The Malaysian fine-tune tends to emit Malay text even for
# English speech. Set WHISPER_MODEL=small to use the standard multilingual model.
MODEL_NAME = os.getenv("WHISPER_MODEL", "./malaysian-faster-whisper-small")
WHISPER_DEVICE = os.getenv("WHISPER_DEVICE", "mps")
WHISPER_COMPUTE_TYPE = os.getenv("WHISPER_COMPUTE_TYPE", "default")

# Default language hint: "en", "ms", or "auto" (auto-detect).
DEFAULT_LANGUAGE = os.getenv("STT_LANGUAGE", "auto").strip().lower()

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:3000",
        "http://127.0.0.1:3000",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

model = WhisperModel(
    MODEL_NAME,
    device=WHISPER_DEVICE,
    compute_type=WHISPER_COMPUTE_TYPE,
)


def resolve_language(requested: Optional[str]) -> Optional[str]:
    value = (requested or DEFAULT_LANGUAGE or "auto").strip().lower()
    if value in ("", "auto", "none"):
        return None
    return value


@app.get("/health")
def health():
    return {
        "status": "ok",
        "model": MODEL_NAME,
        "default_language": DEFAULT_LANGUAGE,
    }


@app.post("/transcribe")
async def transcribe(
    file: UploadFile = File(...),
    language: Optional[str] = Form(None),
):
    suffix = os.path.splitext(file.filename or "audio.webm")[1] or ".webm"

    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        tmp.write(await file.read())
        tmp_path = tmp.name

    lang = resolve_language(language)

    try:
        segments, info = model.transcribe(
            tmp_path,
            task="transcribe",  # never translate; keep the spoken language
            language=lang,
            beam_size=5,
            vad_filter=True,
        )

        text = " ".join(segment.text.strip() for segment in segments).strip()

        return {
            "text": text,
            "language": info.language,
            "language_probability": info.language_probability,
            "requested_language": lang or "auto",
            "model": MODEL_NAME,
        }
    finally:
        try:
            os.remove(tmp_path)
        except Exception:
            pass
