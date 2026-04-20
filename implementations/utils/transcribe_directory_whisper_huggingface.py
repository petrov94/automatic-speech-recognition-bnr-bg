import gc
import os
from pathlib import Path
import argparse
import subprocess
import torch
from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor, pipeline
import torch

def main():
    parser = argparse.ArgumentParser(description="Transcribe Bulgarian audio files in a directory using WhisperX large-v3")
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

    device = "cuda"
    input_dir = args.input_dir
    output_dir = args.output_dir
    language = "bg"

    Path(output_dir).mkdir(parents=True, exist_ok=True)

    print("Loading Whisper large-v3 model for Bulgarian...")
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    torch_dtype = torch.float32

    model_id = "openai/whisper-large-v3"

    model = AutoModelForSpeechSeq2Seq.from_pretrained(
        model_id, torch_dtype=torch_dtype, low_cpu_mem_usage=True, use_safetensors=True
    )
    model.to(device)
    processor = AutoProcessor.from_pretrained(model_id)
    pipe = pipeline(
        "automatic-speech-recognition",
        model=model,
        tokenizer=processor.tokenizer,
        feature_extractor=processor.feature_extractor,
        generate_kwargs={"language": "bulgarian", "task": "transcribe"},
        return_timestamps=True
    )

    audio_extensions = ('.mp3', '.wav')

    for audio_file in os.listdir(input_dir):
        if audio_file.lower().endswith(audio_extensions):
            audio_path = os.path.join(input_dir, audio_file)
            print(f"Processing: {audio_file}")
            
            try:
                output_filename = os.path.splitext(audio_file)[0] + ".txt"
                output_path = os.path.join(output_dir, output_filename)
                result = pipe(
                    audio_path,
                    generate_kwargs={"language": "bulgarian", "task": "transcribe"},
                    return_timestamps=True
                )
                with open(output_path, 'w', encoding='utf-8') as f:
                        f.write(f"{result['text']}\n")
                
                print(f"Transcription saved to: {output_path}")
                
                del audio
                gc.collect()
                
            except Exception as e:
                print(f"Error processing {audio_file}: {str(e)}")

    del model
    gc.collect()
    print("Processing complete.")

if __name__ == "__main__":
    main()