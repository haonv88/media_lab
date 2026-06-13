"""Download all Flux models needed for ComfyUI GGUF img2img - runs downloads in parallel"""
import os, sys, subprocess, time
from pathlib import Path
from huggingface_hub import hf_hub_download

COMFYUI_DIR = Path("/Users/hao/projects/ComfyUI")
VENV_PYTHON = "/Users/hao/projects/music_studio/.venv/bin/python"

downloads = [
    ("city96/FLUX.1-dev-gguf", "flux1-dev-Q5_K_S.gguf", COMFYUI_DIR / "models" / "unet" / "flux1-dev-Q5_K_S.gguf", "UNet (7.7 GB)"),
    ("comfyanonymous/flux_text_encoders", "t5xxl_fp8_e4m3fn.safetensors", COMFYUI_DIR / "models" / "clip" / "t5xxl_fp8_e4m3fn.safetensors", "T5-XXL (4.6 GB)"),
    ("comfyanonymous/flux_text_encoders", "clip_l.safetensors", COMFYUI_DIR / "models" / "clip" / "clip_l.safetensors", "CLIP-L (0.23 GB)"),
    ("madebyollin/taef1", "diffusion_pytorch_model.safetensors", COMFYUI_DIR / "models" / "vae" / "ae.safetensors", "VAE (44 MB)"),
]

# Build a one-shot download script per item
scripts = []
for repo, file, dest, label in downloads:
    if dest.exists():
        print(f"[SKIP] {label} already exists")
        continue
    script = f"""
import sys
from huggingface_hub import hf_hub_download
try:
    path = hf_hub_download(repo_id="{repo}", filename="{file}", local_dir=r"{str(dest.parent)}", local_dir_use_symlinks=False)
    print("DONE: {label}")
except Exception as e:
    print(f"FAIL: {{e}}")
    sys.exit(1)
"""
    scripts.append((label, script))

if not scripts:
    print("All models already downloaded!")
    sys.exit(0)

procs = []
for label, script in scripts:
    print(f"[START] {label}")
    p = subprocess.Popen(
        [VENV_PYTHON, "-c", script],
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        text=True
    )
    procs.append((label, p))

print(f"\n{len(procs)} downloads running in parallel. Waiting...\n")

failed = []
for label, p in procs:
    out, _ = p.communicate()
    if p.returncode == 0:
        print(f"[OK] {label}")
    else:
        print(f"[FAIL] {label}: {out.strip()}")
        failed.append(label)

if failed:
    print(f"\nFailed: {failed}")
    sys.exit(1)
else:
    print("\nAll models downloaded successfully!")
