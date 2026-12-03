import os
import tempfile
import shutil
import threading
from pathlib import Path
import gradio as gr
import spaces

from engine import (
    validate_audio, run_cover_pipeline, VOCAL_PRESETS, MIX_PRESETS,
    MASTER_PRESETS, MAX_SONG_SECONDS, MAX_UPLOAD_MB
)

CSS = """
.gradio-container {max-width: 1120px !important; background:#090b13 !important}
body {background:#090b13}
#hero {padding:26px;border:1px solid #272a42;border-radius:22px;background:linear-gradient(120deg,#17132b,#101b31)}
#hero h1 {font-size:38px;margin:0;color:#f7f5ff}
#hero p {color:#b9b7d0}
.panel {border:1px solid #292d45;border-radius:18px;padding:14px;background:#111522}
"""

def validate_upload(song, reference, permission):
    if not song:
        raise gr.Error("Upload an original song first.")
    if not reference:
        raise gr.Error("Upload or record a voice reference first.")
    if not permission:
        raise gr.Error("Please confirm that you own the reference voice or have permission to use it.")
    try:
        song_info = validate_audio(song, is_song=True)
        ref_info = validate_audio(reference, is_song=False)
    except Exception as exc:
        raise gr.Error(str(exc))
    return (
        f"Song: {song_info['duration']:.1f}s · {song_info['size_mb']:.1f} MB",
        f"Voice reference: {ref_info['duration']:.1f}s · {ref_info['size_mb']:.1f} MB"
    )

@spaces.GPU(duration=60)
def generate(song, reference, vocal_style, mix_style, master_style,
             vocal_level, instrumental_level, reverb, delay, dry_wet, export_format,
             permission, progress=gr.Progress(track_tqdm=True)):
    if not permission:
        raise gr.Error("Please confirm that you own the reference voice or have permission to use it.")
    if not song or not reference:
        raise gr.Error("Both the original song and voice reference are required.")
    try:
        validate_audio(song, is_song=True)
        validate_audio(reference, is_song=False)
        output_path = run_cover_pipeline(
            song=song, reference=reference,
            vocal_style=vocal_style, mix_style=mix_style, master_style=master_style,
            vocal_level=float(vocal_level), instrumental_level=float(instrumental_level),
            reverb=float(reverb), delay=float(delay), dry_wet=float(dry_wet),
            export_format=export_format,
            progress=progress
        )
        export_dir = Path(output_path).parent
        def expire_export():
            shutil.rmtree(export_dir, ignore_errors=True)
        cleanup_timer = threading.Timer(1800, expire_export)
        cleanup_timer.daemon = True
        cleanup_timer.start()
        return output_path, output_path, "Generation completed: a real output file was rendered. This temporary export expires after 30 minutes."
    except Exception as exc:
        raise gr.Error(f"Generation failed: {exc}")

with gr.Blocks(theme=gr.themes.Base(primary_hue="violet", secondary_hue="blue"), css=CSS, title="Voxora AI") as demo:
    gr.HTML("""
    <div id="hero">
      <h1>VOXORA AI <span style="color:#8b7bff">✦</span></h1>
      <p>Turn a song into a cover using a voice you own or have permission to use.</p>
      <p><b>Free-limited GPU:</b> short previews only · no account required on this app · no RVC model upload</p>
    </div>
    """)
    with gr.Row():
        with gr.Column():
            gr.Markdown("### 01 · Original song")
            song = gr.Audio(label="Upload song", type="filepath", sources=["upload"],
                            format="wav")
            gr.Markdown("MP3, WAV, FLAC, M4A, AAC · maximum 20 seconds in the free preview build.")
        with gr.Column():
            gr.Markdown("### 02 · Your voice reference")
            reference = gr.Audio(label="Upload or record your voice", type="filepath",
                                 sources=["upload", "microphone"], format="wav")
            gr.Markdown("Use a clean 5–30 second recording with minimal background music.")
    permission = gr.Checkbox(
        label="I own this voice recording or have permission to use this voice, and I have rights to process the uploaded song.",
        value=False
    )
    with gr.Row():
        song_info = gr.Textbox(label="Song validation", interactive=False)
        ref_info = gr.Textbox(label="Voice validation", interactive=False)
    validate_btn = gr.Button("Validate uploads", variant="secondary")
    validate_btn.click(validate_upload, [song, reference, permission], [song_info, ref_info])

    gr.Markdown("## 03 · Voice and production")
    with gr.Row():
        vocal_style = gr.Dropdown(list(VOCAL_PRESETS), value="Natural Studio", label="Vocal style")
        mix_style = gr.Dropdown(list(MIX_PRESETS), value="Clean Studio Mix", label="Mix preset")
        master_style = gr.Dropdown(list(MASTER_PRESETS), value="Streaming Master", label="Master preset")
    with gr.Accordion("Mix controls", open=False):
        with gr.Row():
            vocal_level = gr.Slider(0.4, 1.6, value=1.0, step=0.05, label="Vocal level")
            instrumental_level = gr.Slider(0.4, 1.6, value=1.0, step=0.05, label="Instrumental level")
        with gr.Row():
            reverb = gr.Slider(0, 0.35, value=0.08, step=0.01, label="Reverb")
            delay = gr.Slider(0, 0.25, value=0.0, step=0.01, label="Delay")
            dry_wet = gr.Slider(0, 1, value=0.85, step=0.05, label="Converted vocal blend")
    export_format = gr.Radio(["WAV", "MP3"], value="WAV", label="Export format")
    generate_btn = gr.Button("Generate song cover", variant="primary", size="lg")
    status = gr.Textbox(label="Job status", interactive=False)
    result_audio = gr.Audio(label="Finished cover", type="filepath")
    download = gr.File(label="Download finished audio")
    generate_btn.click(
        generate,
        [song, reference, vocal_style, mix_style, master_style,
         vocal_level, instrumental_level, reverb, delay, dry_wet, export_format, permission],
        [result_audio, download, status]
    )
    gr.Markdown(
        f"### Free preview limits\n"
        f"Song length: up to {MAX_SONG_SECONDS} seconds · Upload size: up to {MAX_UPLOAD_MB} MB per file.\n\n"
        "Jobs use shared GPU capacity. A provider queue, daily quota, cold start, or model failure may prevent a job from completing. "
        "Processing files are deleted after each job. Generated downloads expire after 30 minutes; there is no persistent export library."
    )

if __name__ == "__main__":
    demo.queue(default_concurrency_limit=1, max_size=8).launch()
