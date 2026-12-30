#!/usr/bin/env bash
# Download the local ASR + diarization + TTS models (sherpa-onnx).
#
# Everything comes from the public sherpa-onnx GitHub releases - no Hugging
# Face token, no gated models. Roughly 500 MB in total.
#
#   ./tools/fetch_asr_models.sh [target_dir]
#
# Layout created under the target dir (default ~/.cache/speech-local/models):
#   asr/paraformer/model.int8.onnx   + tokens.txt
#   vad/silero_vad.onnx
#   diarization/model.onnx                          (pyannote segmentation)
#   diarization/3dspeaker_..._16k.onnx              (speaker embeddings)
#   tts/sherpa-onnx-supertonic-3-tts-int8-2026-05-11/* (Supertonic 3 TTS)
#
# If github.com is unreachable directly, export a proxy first:
#   export HTTPS_PROXY=http://<proxy-host>:<port>

set -euo pipefail

FETCH_FIRERED=0
ARGS=()
for arg in "$@"; do
  if [ "$arg" = "--firered" ]; then FETCH_FIRERED=1; else ARGS+=("$arg"); fi
done
TARGET="${ARGS[0]:-$HOME/.cache/speech-local/models}"
RELEASES="https://github.com/k2-fsa/sherpa-onnx/releases/download"
CURL=(curl -fL --retry 5 --retry-delay 5 --retry-all-errors -C - --connect-timeout 20)

mkdir -p "$TARGET"/{asr,vad,diarization,tts}
TMP="$(mktemp -d)"
trap 'rm -rf "$TMP"' EXIT

fetch() { # fetch <url> <destination>
  local url="$1" dest="$2"
  if [ -s "$dest" ]; then
    echo "  have $(basename "$dest")"
    return 0
  fi
  echo "  get  $(basename "$dest")"
  "${CURL[@]}" -o "$dest" "$url"
}

echo "== ASR (paraformer-zh, int8 ONNX)"
fetch "$RELEASES/asr-models/sherpa-onnx-paraformer-zh-2023-09-14.tar.bz2" "$TMP/asr.tar.bz2"
tar xjf "$TMP/asr.tar.bz2" -C "$TMP"
SRC="$(find "$TMP" -maxdepth 2 -name 'tokens.txt' -printf '%h\n' | head -1)"
if [ -z "$SRC" ]; then echo "ERROR: tokens.txt not found in the ASR archive" >&2; exit 1; fi
mkdir -p "$TARGET/asr/paraformer"
cp -f "$SRC"/*.onnx "$SRC"/tokens.txt "$TARGET/asr/paraformer/" 2>/dev/null || true
[ -f "$TARGET/asr/paraformer/model.int8.onnx" ] || cp -f "$SRC/model.onnx" "$TARGET/asr/paraformer/model.onnx" 2>/dev/null || true
ls -la "$TARGET/asr/paraformer"

if [ "$FETCH_FIRERED" = 1 ]; then
  echo "== ASR (FireRedASR2-AED, int8 ONNX, zh/en)"
  if [ -s "$TARGET/asr/firered/encoder.int8.onnx" ] && [ -s "$TARGET/asr/firered/decoder.int8.onnx" ]; then
    echo "  have firered"
  else
    fetch "$RELEASES/asr-models/sherpa-onnx-fire-red-asr2-zh_en-int8-2026-02-26.tar.bz2" "$TMP/firered.tar.bz2"
    tar xjf "$TMP/firered.tar.bz2" -C "$TMP"
    FR="$(find "$TMP" -maxdepth 2 -name 'encoder.int8.onnx' -printf '%h\n' | head -1)"
    if [ -z "$FR" ]; then echo "ERROR: FireRedASR files not found in the archive" >&2; exit 1; fi
    mkdir -p "$TARGET/asr/firered"
    cp -f "$FR"/encoder.int8.onnx "$FR"/decoder.int8.onnx "$FR"/tokens.txt "$TARGET/asr/firered/"
  fi
  if [ -s "$TARGET/punctuation/model.int8.onnx" ]; then
    echo "  have punctuation"
  else
    echo "== punctuation (CT-Transformer zh/en, int8 ONNX)"
    fetch "$RELEASES/punctuation-models/sherpa-onnx-punct-ct-transformer-zh-en-vocab272727-2024-04-12-int8.tar.bz2" "$TMP/punct.tar.bz2"
    tar xjf "$TMP/punct.tar.bz2" -C "$TMP"
    PUNCT="$(find "$TMP" -maxdepth 2 -name 'model.int8.onnx' -printf '%h\n' | head -1)"
    [ -n "$PUNCT" ] && mkdir -p "$TARGET/punctuation" && cp -f "$PUNCT/model.int8.onnx" "$TARGET/punctuation/"
  fi
fi

echo "== VAD (silero)"
fetch "$RELEASES/asr-models/silero_vad.onnx" "$TARGET/vad/silero_vad.onnx"

echo "== diarization (pyannote segmentation)"
fetch "$RELEASES/speaker-segmentation-models/sherpa-onnx-pyannote-segmentation-3-0.tar.bz2" "$TMP/diar.tar.bz2"
tar xjf "$TMP/diar.tar.bz2" -C "$TMP"
SEG="$(find "$TMP" -maxdepth 2 -name 'model.onnx' -printf '%h\n' | head -1)"
[ -n "$SEG" ] && cp -f "$SEG/model.onnx" "$TARGET/diarization/model.onnx"

echo "== diarization (3dspeaker / eres2net embeddings, zh-cn)"
fetch \
  "$RELEASES/speaker-recongition-models/3dspeaker_speech_eres2net_base_sv_zh-cn_3dspeaker_16k.onnx" \
  "$TARGET/diarization/3dspeaker_speech_eres2net_base_sv_zh-cn_3dspeaker_16k.onnx"

echo "== TTS (Supertonic 3, int8 ONNX)"
SUPER_DIR="$TARGET/tts/sherpa-onnx-supertonic-3-tts-int8-2026-05-11"
if [ ! -s "$SUPER_DIR/text_encoder.int8.onnx" ]; then
  fetch "$RELEASES/tts-models/sherpa-onnx-supertonic-3-tts-int8-2026-05-11.tar.bz2" "$TMP/supertonic.tar.bz2"
  tar xjf "$TMP/supertonic.tar.bz2" -C "$TMP"
  mkdir -p "$SUPER_DIR"
  cp -f "$TMP"/sherpa-onnx-supertonic-3-tts-int8-2026-05-11/* "$SUPER_DIR/"
else
  echo "  have supertonic"
fi

echo
echo "models in $TARGET:"
du -sh "$TARGET"/* 2>/dev/null || true
