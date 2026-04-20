import os
import torch
import torchaudio
import warnings
import tempfile
from fastapi import FastAPI, File, UploadFile
from fastapi.responses import FileResponse
from pyannote.audio import Pipeline as PyAnnotePipeline
from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor, pipeline
from ctc_forced_aligner import (
    load_audio, load_alignment_model, generate_emissions, preprocess_text,
    get_alignments, get_spans, postprocess_results
)
from whisperx.diarize import assign_word_speakers
import whisperx
import pandas as pd
import requests
import re

# Setup
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
warnings.filterwarnings("ignore", message=".*The MPEG_LAYER_III subtype is unknown to TorchAudio.*")

device = "cuda" if torch.cuda.is_available() else "cpu"

HUGGINGFACE_TOKEN = API_KEY
API_KEY = API_KEY
MODEL_NAME = "insait/insait-gemma-2-27b-bg-mixed-19847"
LANGUAGE = "bg"

whisper_pipe = whisperx.load_model("large-v3", device, compute_type="float32")
alignment_model, alignment_tokenizer = load_alignment_model(device, dtype=torch.float32)
diarization_pipeline = PyAnnotePipeline.from_pretrained(
    "pyannote/speaker-diarization-3.1", use_auth_token=HUGGINGFACE_TOKEN
).to(torch.device(device))

app = FastAPI()


def split_text(text, max_length=2048):
    sentences = re.split(r'(?<=[.!?])\s+', text)
    chunks, current_chunk = [], ""
    for sentence in sentences:
        if len(current_chunk) + len(sentence) + 1 > max_length:
            chunks.append(current_chunk.strip())
            current_chunk = sentence
        else:
            current_chunk += " " + sentence
    if current_chunk:
        chunks.append(current_chunk.strip())
    return chunks


def correct_text_with_bggpt(text):
    payload = {
        "model": MODEL_NAME,
        "prompt": f"<bos><start_of_turn>user\nПоправи следния текст, без да даваш обяснения. Върни само коригирания текст:\n{text}\n<end_of_turn>\n<start_of_turn>model\n",
        "max_tokens": 2048,
        "temperature": 0.1,
        "top_k": 20,
        "repetition_penalty": 1.1,
        "stop": ["<end_of_turn>", "<eos>"]
    }
    headers = {
        "apikey": API_KEY,
        "accept": "application/json",
        "content-type": "application/json"
    }
    try:
        response = requests.post("https://api.bggpt.ai/completions", json=payload, headers=headers)
        response.raise_for_status()
        return response.json()['choices'][0]['text'].strip()
    except Exception:
        return text


def process_text(text):
    return "".join(correct_text_with_bggpt(chunk) for chunk in split_text(text))


def format_time(seconds):
    h = int(seconds // 3600)
    m = int((seconds % 3600) // 60)
    s = int(seconds % 60)
    return f"{h:02}:{m:02}:{s:02}"


def write_transcription(segments, output_file):
    with open(output_file, 'w', encoding='utf-8') as f:
        for segment in segments["segments"]:
            start = format_time(segment["start"])
            end = format_time(segment["end"])
            speaker = segment.get("speaker", "Неразпознат Говорещ")
            if speaker.startswith("SPEAKER_"):
                speaker = f"Говорещ {speaker.split('_')[1]}"
            f.write(f"[{start} - {end}] {speaker}:\n{segment['text']}\n\n")

@app.get("/", response_class=FileResponse)
async def serve_index():
    return FileResponse("static/index.html")


@app.post("/upload/")
async def upload_audio(file: UploadFile = File(...)):
    suffix = os.path.splitext(file.filename)[1]
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        tmp.write(await file.read())
        tmp_path = tmp.name

    audio = whisperx.load_audio(tmp_path)
    whisper_result = whisper_pipe.transcribe(audio, language=LANGUAGE)
    if not whisper_result.get("segments"):
        raise HTTPException(status_code=400, detail="Никакъв текст не е извлечен от аудиозаписа.")

    joined_text = "".join([segment["text"] for segment in whisper_result["segments"]])
    fixed_bggpt = process_text(joined_text)

    waveform = load_audio(tmp_path, alignment_model.dtype, alignment_model.device)
    emissions, stride = generate_emissions(alignment_model, waveform)
    tokens_starred, text_starred = preprocess_text(
        fixed_bggpt, romanize=True, language=LANGUAGE, split_size="sentence"
    )
    segments, scores, blank_token = get_alignments(emissions, tokens_starred, alignment_tokenizer)
    spans = get_spans(tokens_starred, segments, blank_token)
    word_timestamps = postprocess_results(text_starred, spans, stride, scores)

    diarization = diarization_pipeline(tmp_path)
    diarize_df = pd.DataFrame([{
        "start": turn.start, "end": turn.end, "speaker": speaker
    } for turn, _, speaker in diarization.itertracks(yield_label=True)])

    result = assign_word_speakers(diarize_df, {"segments": word_timestamps})

    out_file = tmp_path + "_транскрипция.txt"
    write_transcription(result, out_file)

    return FileResponse(out_file, filename=out_file)
