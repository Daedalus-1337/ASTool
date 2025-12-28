
"""
UV SETUP INSTRUCTIONS:
1. Register GPU Torch in pyproject.toml (see conversation history)
2. Add deps: uv add "pyannote.audio>=4.0.0" pydub huggingface_hub
"""

import os
import torch
import torchaudio
import argparse
from pathlib import Path
from pydub import AudioSegment
from pyannote.audio import Pipeline
from huggingface_hub import login

class AudioDiarizer:
    def __init__(self, hf_token):
        print("Authenticating with Hugging Face...")
        login(token=hf_token)
        
        print("Initializing AI Diarization Pipeline (v4.0+)...")
        try:
            self.pipeline = Pipeline.from_pretrained(
                "pyannote/speaker-diarization-3.1",
                token=hf_token
            )
        except Exception as e:
            print(f"Error loading pipeline: {e}")
            raise

        if torch.cuda.is_available():
            print(f"GPU detected ({torch.cuda.get_device_name(0)}). Running on CUDA.")
            self.pipeline.to(torch.device("cuda"))
        else:
            print("No GPU detected. Running on CPU (this will be slower).")

    def process(self, input_path, output_dir, max_segment_ms=10000, min_speakers=None, max_speakers=None):
        input_file = Path(input_path)
        output_path = Path(output_dir)
        
        if not output_path.exists():
            output_path.mkdir(parents=True, exist_ok=True)

        print(f"Analyzing speakers in: {input_file.name}...")
        
        waveform, sample_rate = torchaudio.load(str(input_file))
        
        params = {"waveform": waveform, "sample_rate": sample_rate}
        if min_speakers: params["min_speakers"] = min_speakers
        if max_speakers: params["max_speakers"] = max_speakers
        
        output = self.pipeline(params)
        
        if hasattr(output, 'speaker_diarization'):
            diarization = output.speaker_diarization
        else:
            diarization = output
        
        print(f"Loading audio for slicing...")
        audio = AudioSegment.from_file(str(input_file))
        speaker_counts = {}

        print("Slicing audio based on speaker turns...")
        for turn, _, speaker in diarization.itertracks(yield_label=True):
            start_ms = int(turn.start * 1000)
            end_ms = int(turn.end * 1000)
            duration = end_ms - start_ms
            
            if duration < 500: # Skip noise
                continue
                
            if duration > max_segment_ms:
                for sub_start in range(start_ms, end_ms, max_segment_ms):
                    sub_end = min(sub_start + max_segment_ms, end_ms)
                    self._save_chunk(audio, sub_start, sub_end, speaker, output_path, speaker_counts)
            else:
                self._save_chunk(audio, start_ms, end_ms, speaker, output_path, speaker_counts)

        print(f"Diarization Complete! Results saved to: {output_path.absolute()}")

    def _save_chunk(self, audio, start, end, speaker, output_path, counts):
        counts[speaker] = counts.get(speaker, 0) + 1
        chunk = audio[start:end]
        clean_speaker = str(speaker).replace(" ", "_").replace(".", "")
        filename = f"{clean_speaker}_seg_{counts[speaker]:03d}.wav"
        chunk.export(str(output_path / filename), format="wav")

def main():
    parser = argparse.ArgumentParser(description="Split audio files by speaker using AI diarization.")
    
    # Required positional argument
    parser.add_argument("input", help="Path to the input audio file (wav, mp3, etc.)")
    
    # Optional arguments with flags
    parser.add_argument("-o", "--output", default="diarized_output", help="Output folder name (default: diarized_output)")
    parser.add_argument("--token", help="Hugging Face Access Token (can also set HF_TOKEN env var)")
    parser.add_argument("--max-ms", type=int, default=10000, help="Maximum segment length in milliseconds (default: 10000)")
    parser.add_argument("--min-speakers", type=int, help="Optional: Hint at minimum number of speakers")
    parser.add_argument("--max-speakers", type=int, help="Optional: Hint at maximum number of speakers")

    args = parser.parse_args()

    # Priority: 1. CLI Argument, 2. Environment Variable, 3. Hardcoded Fallback
    hf_token = args.token or os.getenv("HF_TOKEN") or "YOUR_TOKEN_HERE"
    
    if hf_token == "YOUR_TOKEN_HERE" and not os.getenv("HF_TOKEN"):
        print("Error: No Hugging Face token provided. Use --token or set HF_TOKEN environment variable.")
        return

    if not Path(args.input).exists():
        print(f"Error: Could not find file at {args.input}")
        return

    diarizer = AudioDiarizer(hf_token)
    diarizer.process(
        args.input, 
        args.output, 
        max_segment_ms=args.max_ms,
        min_speakers=args.min_speakers,
        max_speakers=args.max_speakers
    )

if __name__ == "__main__":
    main()
