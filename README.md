# speech-local

Local speech service (sherpa-onnx, CPU-only): Chinese ASR (SenseVoice / paraformer-zh, int8 ONNX), speaker diarization (pyannote-segmentation + 3dspeaker/ERes2Net), and text-to-speech.

It exposes an OpenAI-shaped audio API, so clients (e.g. `conversation-transcriber`, Paseo, LocalAI-compatible callers) can use it as a drop-in local backend.

## Endpoints

- `POST /v1/audio/transcriptions` — multipart: `file`, `model`, `language`, `diarize`, `num_speakers`, `response_format`
- `POST /v1/audio/speech` — JSON: `input`, `voice`, `speed`, `lang`, `num_steps`, `response_format`
- `GET /v1/audio/voices`
- `GET /health`

The service listens on `0.0.0.0:8082` by default and has **no authentication** — keep it on a trusted LAN. Set `ASR_HOST=127.0.0.1` to bind loopback-only.

## Setup

```bash
# 1. models (~500 MB, public GitHub releases - no HF token needed)
./tools/fetch_asr_models.sh                 # -> ~/.cache/speech-local/models

# 2. service (separate venv: onnxruntime must not leak into other app venvs)
/usr/bin/python3.14 -m venv ~/.local/share/speech-local/venv
~/.local/share/speech-local/venv/bin/pip install -r requirements.txt

# 3. run
cp deploy/speech-local.service ~/.config/systemd/user/   # assumes clone at ~/Projects/speech-local; edit WorkingDirectory if not
systemctl --user daemon-reload && systemctl --user enable --now speech-local.service
curl http://127.0.0.1:8082/health
```

Manual run:

```bash
ASR_MODEL_DIR=~/.cache/speech-local/models \
  ~/.local/share/speech-local/venv/bin/python services/server.py
```

## Notes

- CPU-only by design (`CUDA_VISIBLE_DEVICES=`; recognizer uses `provider="cpu"`).
- `ffmpeg`/`ffprobe` must be on `PATH` (decodes uploads; transcodes non-wav TTS).
- SenseVoice is tuned for short utterances, so decoding is always VAD-chunked (`ASR_ENGINE=sensevoice` default). `paraformer` can decode one-shot.
- TTS engines: `multilingual` (NeuTTS Mini 1 for zh + Supertonic router for en/others), `supertonic`, `kitten`, `kokoro`, `neutts`, `kitten2mini`, `moss`. `/v1/audio/speech` returns 503 when no TTS model is loaded.
- `/tmp` on this host may be a small RAM tmpfs; the systemd unit sets `TMPDIR=/var/tmp/speech-local` because Starlette spools uploads >1 MB before the handler runs.

## Environment

| var | purpose |
|---|---|
| `ASR_MODEL_DIR` | model directory (default `~/.cache/speech-local/models`) |
| `ASR_ENGINE` | `sensevoice` (default) or `paraformer` |
| `ASR_LANGUAGE` | SenseVoice language hint (default `auto`) |
| `ASR_USE_ITN` | SenseVoice inverse text normalization (default `1`) |
| `ASR_HOST` / `ASR_PORT` | listen address (default `0.0.0.0:8082`) |
| `ASR_NUM_THREADS` | ONNX threads (default: all cores) |
| `ASR_DIARIZATION_SHIFT` | pyannote segmenter window step (default `0.25`) |
| `TTS_ENGINE` | `multilingual`, `supertonic`, `kitten`, `kokoro`, `neutts`, `kitten2mini`, `moss`, or `auto` |
| `TTS_ZH_ENGINE` | zh engine under `multilingual`: `neutts` (default) or `kokoro` |
| `TTS_MODEL_DIR` | TTS model directory |
| `TTS_DEFAULT_SID` | default speaker id/name |
| `TTS_ALT_ENGINE` / `TTS_ALT_MODEL_DIR` | router engine behind `multilingual` (default `supertonic`) |
| `TTS_DEFAULT_SPEED` | default speed (default `1.0`) |
| `TTS_DEFAULT_LANG` | fallback language (default `en`) |
| `TTS_DEFAULT_NUM_STEPS` | Supertonic quality/speed tradeoff (default `5`) |
| `TTS_MAX_CHARS` | max `input` chars per speech request (default `4000`) |
