import whisperx
import gc
import os
from pathlib import Path
import argparse
import subprocess
import torch
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True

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

    print("Loading WhisperX large-v3 model for Bulgarian...")
    model = whisperx.load_model("large-v3-turbo", device, compute_type="float32")

    audio_extensions = ('.mp3', '.wav')

    for audio_file in os.listdir(input_dir):
        if audio_file.lower().endswith(audio_extensions):
            audio_path = os.path.join(input_dir, audio_file)
            print(f"Processing: {audio_file}")
            
            try:
                audio = whisperx.load_audio(audio_path)
                result = model.transcribe(audio, language=language)
                
                output_filename = os.path.splitext(audio_file)[0] + ".txt"
                output_path = os.path.join(output_dir, output_filename)
                
                with open(output_path, 'w', encoding='utf-8') as f:
                    for segment in result["segments"]:
                        f.write(f"{segment['text']}\n")
                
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