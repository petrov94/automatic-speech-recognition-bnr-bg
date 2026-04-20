import gc
import os
from pathlib import Path
import argparse
import subprocess
import torch
import whisper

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

    input_dir = args.input_dir
    output_dir = args.output_dir

    Path(output_dir).mkdir(parents=True, exist_ok=True)

    print("Loading Whisper large-v3 model for Bulgarian...")

    model = whisper.load_model("large-v3-turbo").to("cuda")

    audio_extensions = ('.mp3', '.wav')

    for audio_file in os.listdir(input_dir):
        if audio_file.lower().endswith(audio_extensions):
            audio_path = os.path.join(input_dir, audio_file)
            print(f"Processing: {audio_file}")
            
            try:
                output_filename = os.path.splitext(audio_file)[0] + ".txt"
                output_path = os.path.join(output_dir, output_filename)
                full_text = model.transcribe(audio_path, language="bg", fp16=False)

                with open(output_path, 'w', encoding='utf-8') as f:
                        f.write(f"{full_text['text']}\n")
                
                print(f"Transcription saved to: {output_path}")
                gc.collect()
                
            except Exception as e:
                print(f"Error processing {audio_file}: {str(e)}")

    del model
    gc.collect()
    print("Processing complete.")

if __name__ == "__main__":
    main()