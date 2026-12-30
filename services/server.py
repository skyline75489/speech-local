"""Local speech service (sherpa-onnx): ASR + speaker diarization + TTS.

This is the entrypoint. It wires the ASR and TTS modules into a FastAPI app.

Run:
  ~/.local/share/speech-local/venv/bin/python services/server.py

Endpoints (OpenAI-shaped):
  POST /v1/audio/transcriptions   multipart: file, model, language, diarize
  POST /v1/audio/speech           json: input, voice, speed, response_format
  GET  /v1/audio/voices
  GET  /health
"""

from __future__ import annotations

import asyncio
import os
import shutil
import tempfile
import time
from contextlib import asynccontextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from asr import (
    MODEL_DIR,
    NUM_THREADS,
    AsrState,
    decode_audio,
    load_asr,
    log,
    normalize_language,
    transcribe_samples,
)
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, Response, StreamingResponse
from tts import (
    NEUTTS_ZH_VOICES,
    SUPERTONIC_VOICE_NAMES,
    TTS_DEFAULT_LANG,
    TTS_DEFAULT_NUM_STEPS,
    TTS_DEFAULT_SPEED,
    TTS_FORMATS,
    TTS_MAX_CHARS,
    TTS_PCM_RATE,
    TTS_SENTENCE_GAP,
    TtsState,
    detect_text_lang,
    encode_wav_bytes,
    generate_samples,
    kokoro_voice_names,
    load_tts,
    resolve_voice,
    split_sentences,
    synthesize,
    transcode_audio,
    trim_silence,
    voices_payload,
)


@dataclass
class Models:
    asr: AsrState
    tts: TtsState


MODELS: Models | None = None
# All engines are CPU-bound and multithreaded; serializing inference avoids
# concurrent requests thrashing the same cores (5 parallel calls: 0.6s -> 9.7s).
TTS_LOCK = asyncio.Lock()


@asynccontextmanager
async def lifespan(_: FastAPI):
    global MODELS
    MODELS = Models(asr=load_asr(), tts=load_tts())
    yield


app = FastAPI(title="speech-local", version="1.1", lifespan=lifespan)


# --------------------------------------------------------------------------- api


@app.get("/health")
def health() -> JSONResponse:
    if MODELS is None:
        return JSONResponse(
            {
                "status": "loading",
                "asr": None,
                "engine": None,
                "vad": False,
                "diarization": False,
                "tts": None,
                "tts_engine": None,
                "tts_speakers": 0,
                "model_dir": str(MODEL_DIR),
                "threads": NUM_THREADS,
            }
        )
    asr = MODELS.asr
    tts = MODELS.tts
    return JSONResponse(
        {
            "status": "ok",
            "asr": asr.asr_name,
            "engine": asr.engine,
            "vad": asr.vad_config is not None,
            "diarization": asr.diarizer is not None,
            "tts": tts.name,
            "tts_engine": tts.engine,
            "tts_speakers": tts.tts.num_speakers if tts.ready else 0,
            "model_dir": str(MODEL_DIR),
            "threads": NUM_THREADS,
        }
    )


@app.post("/v1/audio/transcriptions")
async def transcriptions(request: Request) -> JSONResponse:
    # The body is parsed by hand instead of through FastAPI's File()/Form()
    # injection: with Starlette 1.x the injected path rejects multipart bodies
    # that some clients produce ("There was an error parsing the body"), while
    # request.form() parses them fine.
    try:
        form = await request.form()
    except Exception as exc:  # noqa: BLE001 - report the real reason
        log(f"ERROR form parse: {type(exc).__name__}: {exc}")
        return JSONResponse({"error": f"bad multipart body: {exc}"}, status_code=400)

    upload = form.get("file")
    if upload is None or not hasattr(upload, "read"):
        return JSONResponse({"error": "missing 'file' part"}, status_code=400)

    def field(name: str, default: str = "") -> str:
        value = form.get(name, default)
        return value.strip() if isinstance(value, str) else default

    model = field("model", "default")
    language = field("language", "")
    diarize = field("diarize", "true").lower() in ("1", "true", "yes", "on")
    response_format = field("response_format", "verbose_json")
    try:
        speakers_hint = int(field("num_speakers", "0") or 0)
    except ValueError:
        speakers_hint = 0

    if MODELS is None:
        return JSONResponse({"error": "models are still loading"}, status_code=503)

    started = time.time()
    tmpdir = Path(tempfile.mkdtemp(prefix="ct-asr-"))
    try:
        suffix = Path(getattr(upload, "filename", None) or "audio.mp3").suffix or ".mp3"
        target = tmpdir / f"audio{suffix}"
        with open(target, "wb") as fh:
            shutil.copyfileobj(upload.file, fh)

        samples = decode_audio(target)
        if len(samples) == 0:
            return JSONResponse({"error": "empty audio"}, status_code=400)

        segments, duration = transcribe_samples(
            MODELS.asr,
            samples,
            speakers_hint if (speakers_hint and diarize) else None,
            language=normalize_language(language),
        )

        elapsed = time.time() - started
        text = " ".join(seg.text for seg in segments)
        payload: dict[str, Any] = {
            "text": text,
            "duration": round(duration, 3),
            "language": language or "zh",
            "segments": [
                {
                    "id": i,
                    "start": round(seg.start, 3),
                    "end": round(seg.end, 3),
                    "text": seg.text,
                    "speaker": seg.speaker,
                }
                for i, seg in enumerate(segments)
            ],
            "elapsed_s": round(elapsed, 2),
            "rtf": round(elapsed / duration, 3) if duration else None,
            "model": model,
        }
        if response_format == "text":
            return JSONResponse({"text": text})
        return JSONResponse(payload)
    except Exception as exc:  # noqa: BLE001 - the caller is a pipeline, needs a message
        log(f"ERROR {type(exc).__name__}: {exc}")
        return JSONResponse({"error": f"{type(exc).__name__}: {exc}"}, status_code=500)
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)


@app.get("/v1/audio/voices")
def list_voices() -> JSONResponse:
    if MODELS is None or not MODELS.tts.ready:
        return JSONResponse({"error": "TTS model not loaded"}, status_code=503)
    return JSONResponse(voices_payload(MODELS.tts))


@app.post("/v1/audio/speech")
async def speech(request: Request) -> Response:
    if MODELS is None:
        return JSONResponse({"error": "models are still loading"}, status_code=503)
    if not MODELS.tts.ready:
        return JSONResponse({"error": "TTS model not loaded"}, status_code=503)
    primary = MODELS.tts
    try:
        body = await request.json()
    except Exception as exc:
        return JSONResponse({"error": f"invalid json body: {exc}"}, status_code=400)

    text = str(body.get("input") or "").strip()
    if not text:
        return JSONResponse({"error": "missing 'input' text"}, status_code=400)
    if len(text) > TTS_MAX_CHARS:
        return JSONResponse(
            {"error": f"input too long ({len(text)} chars, max {TTS_MAX_CHARS})"},
            status_code=400,
        )

    # Plain clients send no language, so voice selection falls back to the
    # script of the text itself. The TTS backend still gets the explicit
    # value (or the configured default) because some engines reject languages
    # they cannot speak.
    raw_lang = str(body.get("lang") or body.get("language") or "").strip().lower()
    explicit_lang = raw_lang if raw_lang and raw_lang != "auto" else ""
    lang = explicit_lang or TTS_DEFAULT_LANG
    voice_lang = explicit_lang or detect_text_lang(text)
    tts_state, sid, voice_err = resolve_voice(primary, body.get("voice"), lang=voice_lang)
    if voice_err or tts_state is None or sid is None:
        return JSONResponse({"error": voice_err or "voice resolution failed"}, status_code=400)
    if not (0 <= sid < tts_state.tts.num_speakers):
        return JSONResponse(
            {"error": f"voice sid {sid} out of range 0..{tts_state.tts.num_speakers - 1}"},
            status_code=400,
        )
    if tts_state.base_engine == "kokoro":
        voice_name = kokoro_voice_names()[sid]
    elif tts_state.base_engine == "supertonic":
        voice_name = (
            SUPERTONIC_VOICE_NAMES[sid]
            if 0 <= sid < len(SUPERTONIC_VOICE_NAMES)
            else f"style{sid}"
        )
    elif tts_state.base_engine == "neutts":
        voice_name = NEUTTS_ZH_VOICES[sid] if 0 <= sid < len(NEUTTS_ZH_VOICES) else f"voice{sid}"
    else:
        voice_name = ""
    lang_note = f" vlang={voice_lang}" if voice_lang != lang else ""
    voice_note = f" voice={voice_name}" if voice_name else ""
    engine_note = f" engine={tts_state.base_engine}" if tts_state is not primary else ""

    try:
        speed = float(body.get("speed", TTS_DEFAULT_SPEED))
    except (TypeError, ValueError):
        return JSONResponse({"error": "invalid 'speed'"}, status_code=400)
    speed = max(0.5, min(2.0, speed))

    fmt = str(body.get("response_format", "wav")).strip().lower()
    if fmt not in TTS_FORMATS:
        return JSONResponse(
            {
                "error": f"unsupported response_format '{fmt}' "
                f"(expected one of: {', '.join(TTS_FORMATS)})"
            },
            status_code=400,
        )

    started = time.time()
    try:
        try:
            num_steps = int(body.get("num_steps", TTS_DEFAULT_NUM_STEPS))
        except (TypeError, ValueError):
            return JSONResponse({"error": "invalid 'num_steps'"}, status_code=400)
        num_steps = max(1, min(20, num_steps))

        # Raw pcm can be streamed frame-by-frame with no container framing.
        # Yield each sentence as soon as it is synthesized instead of waiting
        # for the entire reply, with a controlled gap between sentences.
        if fmt == "pcm":
            sentences = split_sentences(text)
            first_at = 0.0

            async def pcm_chunks():
                nonlocal first_at
                try:
                    async with TTS_LOCK:
                        for i, sentence in enumerate(sentences):
                            samples, rate = await asyncio.to_thread(
                                generate_samples,
                                tts_state,
                                sentence,
                                sid,
                                speed,
                                lang=voice_lang,
                                num_steps=num_steps,
                            )
                            wav = encode_wav_bytes(trim_silence(samples, rate), rate)
                            pcm, _ = transcode_audio(wav, "pcm")
                            if i == 0:
                                first_at = time.time() - started
                            elif TTS_SENTENCE_GAP > 0:
                                yield b"\x00" * (int(TTS_PCM_RATE * TTS_SENTENCE_GAP) * 2)
                            yield pcm
                except ValueError as exc:
                    log(f"ERROR tts stream (400): {exc}")
                except Exception as exc:
                    log(f"ERROR tts stream {type(exc).__name__}: {exc}")
                log(
                    f"tts(stream): sid={sid} speed={speed} sentences={len(sentences)} "
                    f"chars={len(text)} lang={lang}{lang_note}{voice_note}{engine_note} "
                    f"ttfa={first_at:.2f}s elapsed={time.time() - started:.2f}s"
                )

            return StreamingResponse(
                pcm_chunks(),
                media_type="audio/pcm",
                headers={
                    "X-Audio-Sample-Rate": str(TTS_PCM_RATE),
                    "X-TTS-Speaker-Id": str(sid),
                    "X-TTS-Streaming": "sentences",
                    "X-TTS-Sentence-Count": str(len(sentences)),
                    "Cache-Control": "no-store",
                },
            )

        async with TTS_LOCK:
            out_bytes, mime, dur, sample_rate = await asyncio.to_thread(
                synthesize,
                tts_state,
                text,
                sid,
                speed,
                fmt,
                lang=voice_lang,
                num_steps=num_steps,
            )
        elapsed = time.time() - started
        log(
            f"tts: sid={sid} speed={speed} fmt={fmt} chars={len(text)} "
            f"lang={lang}{lang_note}{voice_note}{engine_note} steps={num_steps} "
            f"dur={dur:.2f}s elapsed={elapsed:.2f}s"
        )
        return Response(
            content=out_bytes,
            media_type=mime,
            headers={
                "X-Audio-Duration": f"{dur:.3f}",
                "X-Audio-Sample-Rate": str(sample_rate),
                "X-TTS-Speaker-Id": str(sid),
            },
        )
    except ValueError as exc:
        return JSONResponse({"error": str(exc)}, status_code=400)
    except Exception as exc:
        log(f"ERROR tts {type(exc).__name__}: {exc}")
        return JSONResponse({"error": f"{type(exc).__name__}: {exc}"}, status_code=500)


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        app,
        host=os.environ.get("ASR_HOST", "127.0.0.1"),
        port=int(os.environ.get("ASR_PORT", "8082")),
        log_level="info",
    )
