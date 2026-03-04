import os
import subprocess

def preprocess_audio(input_path):
    """
    Convert audio to 16kHz mono WAV for STT
    """

    # Fast path: already 16kHz mono WAV, no conversion needed.
    if input_path.lower().endswith(".wav"):
        probe_cmd = [
            "ffprobe",
            "-v", "error",
            "-select_streams", "a:0",
            "-show_entries", "stream=sample_rate,channels",
            "-of", "default=noprint_wrappers=1:nokey=0",
            input_path,
        ]
        try:
            probe = subprocess.run(
                probe_cmd,
                capture_output=True,
                text=True,
                check=True,
            )
            values = {}
            for line in probe.stdout.splitlines():
                line = line.strip()
                if "=" in line:
                    key, value = line.split("=", 1)
                    values[key.strip()] = value.strip()
            if values.get("channels") == "1" and values.get("sample_rate") == "16000":
                return input_path
        except Exception:
            pass

    # create new output file name
    base, ext = os.path.splitext(input_path)
    output_path = base + "_proc.wav"

    cmd = [
        "ffmpeg",
        "-y",
        "-i", input_path,
        "-ac", "1",                 # mono
        "-ar", "16000",             # 16kHz
        "-af", "highpass=f=80,lowpass=f=3000",
        output_path
    ]

    subprocess.run(cmd, check=True)

    return output_path
