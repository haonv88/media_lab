"""Robust batch Flux GGUF generation, one image at a time"""
import os, sys, time, json, uuid, glob, shutil
from pathlib import Path
import requests, urllib.parse

SERVER_URL = "http://127.0.0.1:8188"
COMFY_DIR = Path("/Users/hao/projects/ComfyUI")
VENV_PY = "/Users/hao/projects/ComfyUI/venv/bin/python"
ASSETS_DIR = Path(__file__).parent / "cinematic_assets_v1"
REAL_PHOTOS_DIR = ASSETS_DIR / "_real_photos"
CLIENT_ID = str(uuid.uuid4())
NEGATIVE = "distorted face, bad eyes, asymmetrical face, ugly, deformed, blurry, low quality, cartoon, anime, illustration, painting, watermark, text"

from image_prompts_v2_photorealistic import SCENES
prompts = [s[3] for s in SCENES]

photo_files = sorted(glob.glob(str(REAL_PHOTOS_DIR / "*.jpg")))
print(f"Found {len(photo_files)} base photos, {len(prompts)} prompts")

# Copy all photos to ComfyUI input
print("Uploading photos...")
uploaded = {}
for i, photo_path in enumerate(photo_files):
    fname = f"flux_base_{i:02d}.png"
    shutil.copy2(photo_path, COMFY_DIR / "input" / fname)
    uploaded[i] = fname
print(f"Uploaded {len(uploaded)} photos")

def build_workflow(img_filename, prompt_text, seed):
    return {
        "1": {"class_type": "UnetLoaderGGUF", "inputs": {"unet_name": "flux1-dev-Q3_K_S.gguf"}},
        "2": {"class_type": "DualCLIPLoaderGGUF", "inputs": {"clip_name1": "clip_l.safetensors", "clip_name2": "t5xxl_fp8_e4m3fn.safetensors", "type": "flux"}},
        "3": {"class_type": "VAELoader", "inputs": {"vae_name": "ae.safetensors"}},
        "4": {"class_type": "LoadImage", "inputs": {"image": img_filename}},
        "5": {"class_type": "VAEEncode", "inputs": {"pixels": ["4", 0], "vae": ["3", 0]}},
        "6": {"class_type": "CLIPTextEncodeFlux", "inputs": {"clip_l": prompt_text, "t5xxl": prompt_text, "guidance": 3.5, "clip": ["2", 0]}},
        "7": {"class_type": "CLIPTextEncodeFlux", "inputs": {"clip_l": NEGATIVE, "t5xxl": NEGATIVE, "guidance": 3.5, "clip": ["2", 0]}},
        "8": {"class_type": "KSampler", "inputs": {"seed": seed, "steps": 10, "cfg": 1.0, "sampler_name": "euler", "scheduler": "sgm_uniform", "denoise": 0.75, "model": ["1", 0], "positive": ["6", 0], "negative": ["7", 0], "latent_image": ["5", 0]}},
        "9": {"class_type": "VAEDecode", "inputs": {"samples": ["8", 0], "vae": ["3", 0]}},
        "10": {"class_type": "SaveImage", "inputs": {"filename_prefix": "flux_scene", "images": ["9", 0]}},
    }

def wait_for_result(pid, timeout=3600):
    t0 = time.time()
    last = ""
    while time.time() - t0 < timeout:
        time.sleep(2)
        hr = requests.get(f"{SERVER_URL}/history/{pid}", timeout=5)
        elapsed = time.time() - t0
        if hr.status_code == 200 and hr.json():
            history = hr.json().get(pid, {})
            outputs = history.get("outputs", {})
            for nid, no in outputs.items():
                if "images" in no and no["images"]:
                    return no["images"][0], elapsed
            status = history.get("status", {})
            s = status.get("status_str", "")
            if s == "error":
                msgs = status.get("messages", [])
                for m in msgs:
                    if m[0] == "execution_error":
                        err = m[1].get("exception_message", "unknown error")
                        print(f"  ERROR: {err}")
                return None, elapsed
        # Queue status
        qr = requests.get(f"{SERVER_URL}/queue", timeout=5)
        qd = qr.json()
        running = len(qd.get("queue_running", []))
        pending = len(qd.get("queue_pending", []))
        now = time.strftime('%H:%M:%S')
        status = f"  [{now}] {elapsed:.0f}s queue:{running}r/{pending}p"
        if status != last or int(elapsed) % 60 == 0:
            sys.stdout.write("\r" + status + "    ")
            sys.stdout.flush()
            last = status
    return None, timeout

def download_image(img_info, save_path):
    params = urllib.parse.urlencode({"filename": img_info["filename"], "subfolder": img_info.get("subfolder", ""), "type": "output"})
    r = requests.get(f"{SERVER_URL}/view?{params}", timeout=60)
    r.raise_for_status()
    with open(save_path, "wb") as f:
        f.write(r.content)
    return len(r.content)

# Main generation loop
ASSETS_DIR.mkdir(parents=True, exist_ok=True)
start_idx = 0
existing = sorted(glob.glob(str(ASSETS_DIR / "flux_*.png")))
if existing:
    print(f"Found {len(existing)} existing images, will skip those")

for idx in range(start_idx, len(prompts)):
    photo_idx = idx % len(photo_files)
    img_file = uploaded[photo_idx]
    prompt_text = prompts[idx]
    seed = 100 + idx
    out_path = ASSETS_DIR / f"flux_{idx+1:02d}.png"

    if out_path.exists():
        print(f"\n[{idx+1}/{len(prompts)}] {out_path.name} exists, skipping")
        continue

    print(f"\n[{idx+1}/{len(prompts)}] Generating...")
    print(f"  Seed: {seed}, Base: {img_file}")
    print(f"  Prompt: {prompt_text[:90]}...")

    workflow = build_workflow(img_file, prompt_text, seed)
    payload = {"prompt": workflow, "client_id": CLIENT_ID}
    r = requests.post(f"{SERVER_URL}/prompt", json=payload)
    if r.status_code != 200:
        print(f"  FAILED to send prompt: {r.text[:200]}")
        continue
    pid = r.json()["prompt_id"]

    result, elapsed = wait_for_result(pid)
    if result is None:
        print(f"\n  FAILED after {elapsed:.0f}s")
        # Restart ComfyUI server to clear MPS memory
        print("  Restarting ComfyUI server to clear memory...")
        import subprocess
        subprocess.run(["pkill", "-f", "main.py --force-fp16"], capture_output=True)
        time.sleep(3)
        subprocess.Popen(
            [VENV_PY, str(COMFY_DIR / "main.py"), "--force-fp16", "--use-split-cross-attention"],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, cwd=str(COMFY_DIR)
        )
        for _ in range(60):
            time.sleep(2)
            try:
                r = requests.get(f"{SERVER_URL}/history", timeout=2)
                if r.status_code == 200: break
            except: pass
        print("  Server restarted")
        continue

    size = download_image(result, out_path)
    print(f"\n  SAVED: {out_path.name} ({size//1024} KB) in {elapsed:.0f}s")

    # Free MPS memory between images
    try:
        requests.post(f"{SERVER_URL}/free", json={"unload_models": True, "free_memory": True}, timeout=5)
    except:
        pass

print(f"\nDone! Generated {len(prompts) - start_idx} new images.")
