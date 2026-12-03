import os
import shutil
import subprocess
import tempfile
from pathlib import Path

import soundfile as sf

MAX_SONG_SECONDS = 20
MAX_UPLOAD_MB = 20

# Each vocal preset changes Seed-VC inference and/or the post-conversion vocal chain.
VOCAL_PRESETS = {
    "Natural Studio": {"steps": 5, "shift": 0, "eq": "equalizer=f=3200:t=q:w=1:g=1"},
    "Melodic Rap": {"steps": 5, "shift": 0, "eq": "equalizer=f=4200:t=q:w=1:g=2"},
    "Trap Vocal": {"steps": 4, "shift": 0, "eq": "equalizer=f=5000:t=q:w=1:g=2"},
    "Emotional Singing": {"steps": 6, "shift": 0, "eq": "equalizer=f=2800:t=q:w=1:g=1.5"},
    "Deep Rap Voice": {"steps": 5, "shift": -2, "eq": "equalizer=f=180:t=q:w=1:g=2"},
    "Smooth R&B": {"steps": 6, "shift": 0, "eq": "equalizer=f=9000:t=q:w=1:g=-1"},
    "Auto-Tuned Rap": {"steps": 4, "shift": 0, "eq": "equalizer=f=1200:t=q:w=1:g=1"},
    "Soulful Singing": {"steps": 6, "shift": 0, "eq": "equalizer=f=3500:t=q:w=1:g=1.5"},
    "Aggressive Rap": {"steps": 4, "shift": 0, "eq": "equalizer=f=2500:t=q:w=1:g=3"},
    "Soft Vocals": {"steps": 5, "shift": 0, "eq": "equalizer=f=6000:t=q:w=1:g=-1.5"},
    "Clean Pop": {"steps": 5, "shift": 0, "eq": "equalizer=f=4500:t=q:w=1:g=1.5"},
    "Dark Vocal": {"steps": 5, "shift": -1, "eq": "equalizer=f=7000:t=q:w=1:g=-3"},
}
MIX_PRESETS = {
    "Clean Studio Mix": {"compression": 2.0, "gain": 0},
    "Radio Ready": {"compression": 3.0, "gain": 1},
    "Modern Trap Mix": {"compression": 4.0, "gain": 1},
    "Warm Analog Mix": {"compression": 2.5, "gain": 0, "warm": True},
    "Wide Stereo Mix": {"compression": 2.0, "gain": 0, "wide": True},
    "Vocal Forward": {"compression": 3.5, "gain": 2},
    "Balanced Mix": {"compression": 2.0, "gain": 0},
    "Raw Studio": {"compression": 1.0, "gain": 0},
}
MASTER_PRESETS = {
    "Streaming Master": {"loudness": -14, "true_peak": -1.0},
    "Loud Trap Master": {"loudness": -9, "true_peak": -1.0},
    "Warm Master": {"loudness": -13, "true_peak": -1.2},
    "Clean Master": {"loudness": -14, "true_peak": -1.0},
    "Punchy Master": {"loudness": -10, "true_peak": -1.0},
    "Smooth Master": {"loudness": -15, "true_peak": -1.5},
}

def _run(args, timeout=300):
    proc = subprocess.run(args, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                          text=True, timeout=timeout)
    if proc.returncode != 0:
        tail = (proc.stdout or "")[-3500:]
        raise RuntimeError(f"Command failed ({proc.returncode}): {' '.join(map(str,args[:5]))}\n{tail}")
    return proc.stdout or ""

def _ffprobe(path):
    out = subprocess.check_output([
        "ffprobe", "-v", "error", "-show_entries", "format=duration,size",
        "-of", "default=noprint_wrappers=1", str(path)
    ], text=True)
    vals = {}
    for line in out.splitlines():
        if "=" in line:
            k, v = line.split("=", 1)
            vals[k] = float(v)
    return vals

def validate_audio(path, is_song=False):
    if not path or not os.path.isfile(path):
        raise ValueError("The uploaded audio file could not be found.")
    size = os.path.getsize(path)
    if size > MAX_UPLOAD_MB * 1024 * 1024:
        raise ValueError(f"File is larger than the {MAX_UPLOAD_MB} MB free-preview limit.")
    info = _ffprobe(path)
    duration = info.get("duration", 0)
    if duration <= 0:
        raise ValueError("The audio file has no readable duration.")
    if is_song and duration > MAX_SONG_SECONDS:
        raise ValueError(f"Free preview mode supports songs up to {MAX_SONG_SECONDS} seconds. Shorten the song and retry.")
    if not is_song and not (3 <= duration <= 30):
        raise ValueError("Voice reference must be between 3 and 30 seconds.")
    return {"duration": duration, "size_mb": size / (1024 * 1024)}

def _find_audio(folder):
    files = list(Path(folder).rglob("*.wav"))
    if not files:
        raise RuntimeError("Seed-VC completed without producing a WAV file.")
    return max(files, key=lambda p: p.stat().st_mtime)

def run_cover_pipeline(song, reference, vocal_style, mix_style, master_style,
                       vocal_level=1.0, instrumental_level=1.0, reverb=0.08,
                       delay=0.0, dry_wet=0.85, export_format="WAV", progress=None):
    seed_dir = Path(os.getenv("SEED_VC_DIR", "seed-vc")).resolve()
    inference = seed_dir / "inference.py"
    if not inference.exists():
        raise RuntimeError(
            "Seed-VC source is missing. Add the official Plachtaa/seed-vc repository "
            "to a folder named 'seed-vc' at the Space root. No conversion was attempted."
        )
    if shutil.which("ffmpeg") is None or shutil.which("ffprobe") is None:
        raise RuntimeError("FFmpeg and ffprobe must be installed in the Space runtime.")

    work = Path(tempfile.mkdtemp(prefix="voxora-"))
    try:
        if progress:
            progress(0.05, desc="Preparing audio inputs")
        # Normalize inputs for predictable processing.
        song_wav = work / "song.wav"
        ref_wav = work / "reference.wav"
        _run(["ffmpeg", "-y", "-i", str(song), "-vn", "-ac", "2", "-ar", "44100", str(song_wav)])
        _run(["ffmpeg", "-y", "-i", str(reference), "-vn", "-ac", "1", "-ar", "44100", str(ref_wav)])

        if progress:
            progress(0.18, desc="Separating vocals and instrumental with Demucs")
        # Real Demucs vocal/instrumental separation.
        sep_dir = work / "separated"
        _run(["python", "-m", "demucs", "-n", "htdemucs", "--two-stems=vocals",
              "-o", str(sep_dir), str(song_wav)], timeout=240)
        demucs_song_dir = sep_dir / "htdemucs" / "song"
        vocals = demucs_song_dir / "vocals.wav"
        instrumental = demucs_song_dir / "no_vocals.wav"
        if not vocals.exists() or not instrumental.exists():
            raise RuntimeError("Demucs did not create both vocals.wav and no_vocals.wav.")

        if progress:
            progress(0.45, desc="Vocal separation complete; preparing voice conversion")
        # Real zero-shot Seed-VC singing conversion.
        vp = VOCAL_PRESETS[vocal_style]
        converted_dir = work / "converted"
        converted_dir.mkdir()
        _run([
            "python", str(inference),
            "--source", str(vocals),
            "--target", str(ref_wav),
            "--output", str(converted_dir),
            "--diffusion-steps", str(vp["steps"]),
            "--f0-condition", "True",
            "--auto-f0-adjust", "False",
            "--semi-tone-shift", str(vp["shift"]),
            "--fp16", "True",
        ], timeout=240)
        converted = _find_audio(converted_dir)
        if progress:
            progress(0.78, desc="Voice conversion complete; mixing vocals")
        # Apply actual vocal effects and mix with the separated original instrumental.
        mp = MIX_PRESETS[mix_style]
        master = MASTER_PRESETS[master_style]
        vocal_gain = max(0.05, float(vocal_level))
        inst_gain = max(0.05, float(instrumental_level))
        wet_gain = vocal_gain * max(0.0, min(1.0, float(dry_wet)))
        dry_gain = vocal_gain * (1.0 - max(0.0, min(1.0, float(dry_wet))))
        preset_gain = 10 ** (float(mp.get("gain", 0)) / 20.0)
        filters = [
            vp["eq"],
            f"acompressor=threshold=0.125:ratio={mp['compression']}:attack=15:release=120",
            f"volume={wet_gain * preset_gain}",
        ]
        if mp.get("warm"):
            filters.append("equalizer=f=180:t=q:w=1:g=1.2")
        if mp.get("wide"):
            filters.append("stereotools=mlev=1:slev=1.25")
        if reverb > 0:
            filters.append(f"aecho=0.8:0.88:60:{min(0.8, float(reverb))}")
        if delay > 0:
            filters.append(f"aecho=0.8:0.7:250:{min(0.8, float(delay))}")
        vocal_filter = ",".join(filters)

        mixed = work / "mixed.wav"
        filter_complex = (
            f"[0:a]{vocal_filter}[wet];"
            f"[1:a]volume={dry_gain}[dry];"
            f"[wet][dry]amix=inputs=2:duration=longest:normalize=0[v];"
            f"[2:a]volume={inst_gain}[i];"
            f"[v][i]amix=inputs=2:duration=longest:normalize=0[m]"
        )
        _run(["ffmpeg", "-y", "-i", str(converted), "-i", str(vocals), "-i", str(instrumental),
              "-filter_complex", filter_complex, "-map", "[m]", "-ar", "44100",
              "-ac", "2", str(mixed)], timeout=120)

        if progress:
            progress(0.88, desc="Mix complete; applying mastering")
        # Actual mastering: loudness normalization and true-peak limiting.
        mastered = work / "voxora_master.wav"
        loudness = master["loudness"]
        peak = master["true_peak"]
        _run(["ffmpeg", "-y", "-i", str(mixed),
              "-af", f"loudnorm=I={loudness}:TP={peak}:LRA=11,alimiter=limit=0.95",
              "-ar", "44100", "-ac", "2", str(mastered)], timeout=120)

        # Copy completed artifact out of temporary processing directory; Gradio will serve it.
        outdir = Path(tempfile.mkdtemp(prefix="voxora-export-"))
        if export_format == "MP3":
            final_path = outdir / "voxora-cover.mp3"
            _run(["ffmpeg", "-y", "-i", str(mastered), "-codec:a", "libmp3lame",
                  "-b:a", "320k", str(final_path)])
        else:
            final_path = outdir / "voxora-cover.wav"
            shutil.copy2(mastered, final_path)
        if progress:
            progress(1.0, desc="Export rendered")
        return str(final_path)
    finally:
        shutil.rmtree(work, ignore_errors=True)
