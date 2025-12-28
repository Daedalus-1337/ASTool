import os
from pathlib import Path
from pydub import AudioSegment
from pydub.silence import split_on_silence

def split_audio(input_path, output_dir="output", min_silence=500, silence_thresh=-40, max_segment_ms=10000):
    """
    Splits an audio file into segments based on silence and a maximum length.
    """
    # Convert string path to a Path object to handle Windows/Mac/Linux differences
    input_file = Path(input_path)
    output_path = Path(output_dir)
    
    if not output_path.exists():
        output_path.mkdir(parents=True, exist_ok=True)

    if not input_file.exists():
        print(f"Error: The file '{input_file}' does not exist.")
        return

    print(f"Loading {input_file.name}...")
    try:
        audio = AudioSegment.from_file(str(input_file))
    except Exception as e:
        print(f"Could not load audio: {e}")
        return
    
    print("Analyzing silence and segments...")
    chunks = split_on_silence(
        audio, 
        min_silence_len=min_silence,
        silence_thresh=silence_thresh,
        keep_silence=300 
    )
    
    processed_chunks = []
    for chunk in chunks:
        if len(chunk) > max_segment_ms:
            for start in range(0, len(chunk), max_segment_ms):
                processed_chunks.append(chunk[start : start + max_segment_ms])
        else:
            processed_chunks.append(chunk)

    print(f"Exporting {len(processed_chunks)} segments...")
    for i, chunk in enumerate(processed_chunks):
        filename = f"segment_{i+1:03d}.wav"
        target_file = output_path / filename
        chunk.export(str(target_file), format="wav")
        
    print(f"Done! Files saved in: {output_path.absolute()}")

if __name__ == "__main__":
    # USE RAW STRINGS (r"path") for Windows paths to avoid SyntaxErrors
    # Or use forward slashes which Python accepts on Windows
    FILE_PATH = r"C:\code\AudioSpliter\vedalXcerber.wav" 
    MAX_LEN = 10000 
    
    split_audio(FILE_PATH, max_segment_ms=MAX_LEN)
