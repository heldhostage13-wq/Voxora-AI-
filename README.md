# Voxora AI — Free-limited ZeroGPU starter

A no-login, Gradio-based AI song-cover studio scaffold for Hugging Face Spaces ZeroGPU.

## Important reality check

This project is **not yet deployed or production-tested**. It is designed to run as a public Hugging Face Gradio Space using ZeroGPU. Free ZeroGPU has strict daily GPU quotas and queueing. Current Hugging Face documentation lists approximately 2 GPU minutes/day for unauthenticated visitors and 5 GPU minutes/day for free-account users. This makes it suitable for short, limited previews—not unlimited full-length song generation.

The initial configuration caps source songs at **20 seconds** and uses a 60-second GPU reservation with low diffusion-step presets to reduce failed jobs and quota exhaustion. This is a preview-quality compromise, not a high-quality full-song production configuration. Do not advertise full-length generation until longer jobs have been tested against the actual GPU runtime.

## Engines

- **Vocal separation:** Demucs (`htdemucs`, two-stem vocals/instrumental).
- **Singing voice conversion:** Seed-VC's zero-shot singing model (`f0-condition=True`); users provide a short voice reference and do not upload `.pth` files or train models.
- **Mix/master:** FFmpeg audio filters, applied to actual audio.
- **Queue/GPU:** Hugging Face Spaces ZeroGPU (`spaces.GPU`).

Seed-VC's upstream repository was archived on November 21, 2025 and is GPL-3.0. Review its license and all model/checkpoint terms before public or commercial deployment. Its upstream dependencies may need compatibility adjustments for the current ZeroGPU PyTorch runtime. Demucs source is MIT, but verify the terms applicable to pretrained weights and training data before commercial use.

## Create the Space

1. Create a Hugging Face account and open https://huggingface.co/new-space.
2. Name it `voxora-ai-engine`.
3. Select **Gradio** as the SDK.
4. Select the free ZeroGPU hardware option if it is available to your account.
5. Upload all files from this folder to the Space repository.
6. Add the Seed-VC source code to a folder named `seed-vc` at the project root. If using Git, run `git submodule add https://github.com/Plachtaa/seed-vc.git seed-vc` and push the submodule reference; for a web upload, download the official repository ZIP and upload its contents into `seed-vc/`. Official repository: https://github.com/Plachtaa/seed-vc
   - The upstream repository is archived. Keep its license file and notices intact.
   - Do not upload your own trained model. The inference script downloads its public pretrained singing checkpoint automatically.
7. The Space build installs dependencies from `requirements.txt`.
8. Check the Space **Logs**. Do not publish the service as working until model downloads, separation, conversion, mixing, and an actual downloadable result have all succeeded.

## ZeroGPU compatibility and limitations

- ZeroGPU is designed for Gradio Spaces; this starter therefore uses Gradio rather than a generic FastAPI GPU server.
- GPU time is allocated to a decorated function and is quota-limited.
- The free tier is not a reliable always-on production GPU.
- If the Space is sleeping, queued, out of quota, or the model fails to load, users must see an error—not a fake success.
- A public no-login Space may still have provider-side rate limits. Add abuse protection before opening it to the public.

## Environment and safety

No API key is required for the public pretrained model download. Do not place private tokens in browser JavaScript or commit secrets to Git.

The app:
- requires users to confirm they own the reference voice or have permission;
- validates file type and duration;
- uses a temporary working directory;
- deletes temporary audio after each job;
- does not retain an export library between sessions.

## Run locally (CPU is slow)

Python 3.10 is recommended. The Space build installs FFmpeg from `packages.txt` and CUDA-enabled PyTorch 2.8 from the PyTorch CUDA 12.6 wheel index. Install Python requirements, place Seed-VC source in `seed-vc/`, then run:

```bash
pip install -r requirements.txt
python app.py
```

For local GPU use, install the PyTorch build compatible with your CUDA version before installing the remaining requirements. CPU inference may be too slow for practical use.

## What is implemented in this starter

- Separate original-song and voice-reference inputs, including microphone recording.
- Format, size, and duration validation.
- Real Demucs separation and Seed-VC command invocation.
- Preset-to-parameter mappings that alter conversion/mix/master settings.
- FFmpeg-based recombination, effects, loudness normalization, and MP3/WAV export.
- Actual job errors are surfaced to the user.
- No placeholder audio or fabricated completion state.

## What still requires deployment testing

- Install/compatibility of Seed-VC dependencies on the selected ZeroGPU runtime.
- Actual ZeroGPU duration/quota behavior for the full pipeline.
- Model download and inference on the current ZeroGPU hardware.
- Audio quality and alignment on representative songs.
- Public endpoint abuse protection and privacy/retention verification.

Do not claim the end-to-end workflow is operational until these tests pass.
