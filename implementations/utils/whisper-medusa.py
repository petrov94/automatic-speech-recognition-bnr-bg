import gc
import os
from pathlib import Path
import argparse
import subprocess
import torch
import torchaudio
import math
from whisper_medusa import WhisperMedusaModel
from transformers import WhisperProcessor

os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

def main():
    parser = argparse.ArgumentParser(description="Transcribe Bulgarian audio files in a directory using Whisper-Medusa")
    parser.add_argument(
        "--input-dir",
        type=str,
        required=True,
        help="Path to directory containing Bulgarian audio files"
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        required=True,
        help="Path to directory where transcriptions will be saved"
    )
    args = parser.parse_args()

    input_dir = Path(args.input_dir).resolve()
    output_dir = Path(args.output_dir).resolve()

    if not input_dir.exists():
        print(f"Error: Input directory '{input_dir}' does not exist.")
        return
    if not input_dir.is_dir():
        print(f"Error: '{input_dir}' is not a directory.")
        return

    output_dir.mkdir(parents=True, exist_ok=True)

    try:
        subprocess.run(["ffmpeg", "-version"], check=True, capture_output=True)
        print("FFmpeg is installed.")
    except (subprocess.CalledProcessError, FileNotFoundError):
        print("Error: FFmpeg is not installed or not found. Please install FFmpeg to process MP3 files.")
        return

    print("Loading Whisper-Medusa model for Bulgarian...")
    model_name = "aiola/whisper-medusa-multilingual"
    try:
        model = WhisperMedusaModel.from_pretrained(model_name)
        processor = WhisperProcessor.from_pretrained(model_name)
    except Exception as e:
        print(f"Error loading model or processor: {str(e)}")
        return

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)

    audio_extensions = ('.mp3', '.wav')

    for audio_file in os.listdir(input_dir):
        if audio_file.lower().endswith(audio_extensions):
            audio_path = input_dir / audio_file
            print(f"Processing: {audio_file}")
            print(f"Full path: {audio_path}")

            try:
                if not audio_path.exists():
                    print(f"Error: File '{audio_path}' does not exist.")
                    continue
                if not os.access(audio_path, os.R_OK):
                    print(f"Error: No read permission for '{audio_path}'.")
                    continue

                output_filename = audio_path.stem + ".txt"
                output_path = output_dir / output_filename

                SAMPLING_RATE = 16000
                language = "bg"

                input_speech, sr = torchaudio.load(audio_path)
                print(f"Input speech shape before processing: {input_speech.shape}")
                if sr != SAMPLING_RATE:
                    print(f"Resampling {audio_file} from {sr} Hz to {SAMPLING_RATE} Hz")
                    input_speech = torchaudio.transforms.Resample(sr, SAMPLING_RATE)(input_speech)

                if input_speech.shape[0] > 1:
                    input_speech = input_speech.mean(dim=0, keepdim=True)
                    print(f"Averaged stereo to mono, new shape: {input_speech.shape}")
                input_speech = input_speech.squeeze(0)
                print(f"Input speech shape after squeeze: {input_speech.shape}")

                duration = input_speech.size(0) / SAMPLING_RATE
                chunk_duration = 30  # seconds
                num_chunks = math.ceil(duration / chunk_duration)
                print(f"Audio duration: {duration:.2f} seconds, splitting into {num_chunks} chunks")

                transcriptions = []
                for i in range(num_chunks):
                    start_sample = int(i * chunk_duration * SAMPLING_RATE)
                    end_sample = int(min((i + 1) * chunk_duration * SAMPLING_RATE, input_speech.size(0)))
                    chunk = input_speech[start_sample:end_sample]
                    print(f"Processing chunk {i+1}/{num_chunks}: {start_sample/SAMPLING_RATE:.2f} to {end_sample/SAMPLING_RATE:.2f} seconds")

                    input_features = processor(chunk, return_tensors="pt", sampling_rate=SAMPLING_RATE).input_features
                    print(f"Input features shape for chunk {i+1}: {input_features.shape}")
                    input_features = input_features.to(device)

                    model_output = model.generate(input_features, language=language, max_length=512)
                    predict_ids = model_output[0]
                    pred = processor.decode(predict_ids, skip_special_tokens=True)
                    print(f"Transcription for chunk {i+1}: {pred}")
                    transcriptions.append(pred)

                full_transcription = "".join(transcriptions)

                with open(output_path, 'w', encoding='utf-8') as f:
                    f.write(full_transcription + "\n")

                print(f"Transcription saved to: {output_path}")
                gc.collect()
                torch.cuda.empty_cache()

            except Exception as e:
                print(f"Error processing {audio_file}: {str(e)}")
                continue

    del model
    gc.collect()
    torch.cuda.empty_cache()
    print("Processing complete.")

if __name__ == "__main__":
    main()