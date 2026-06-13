"""Quick test: 1 image with ComfyUI Flux GGUF"""
import os, sys, time, json, uuid, subprocess, shutil
import requests, urllib.parse
from pathlib import Path

COMIFY_DIR = Path("/Users/hao/projects/ComfyUI")
VENV_PY = "/Users/hao/projects/ComfyUI/venv/bin/python"
MAIN_PY = COMIFY_DIR / "main.py"
INPUT_DIR = COMIFY_DIR / "input"
OUTPUT_DIR = COMIFY_DIR / "output"
SERVER_URL = "http://127.0.0.1:8188"
CLIENT_ID = str(uuid.uuid4())

# VENV_PY may not exist, fall back to project venv
if not os.path.exists(VENV_PY):
    VENV_PY = "/Users/hao/projects/music_studio/.venv/bin/python"

import image_prompts_v2_photorealistic
prompt = image_prompts_v2_photorealistic.SCENES[0][-1]  # (start, end, filename, prompt)
negative = "distorted face, bad eyes, asymmetrical face, ugly, deformed, blurry, low quality, cartoon, anime, illustration, painting, watermark, text"

print(f"Prompt: {prompt[:100]}...")

# Launch server
print("Starting ComfyUI server...")
proc = subprocess.Popen(
    [VENV_PY, str(MAIN_PY), "--force-fp16"],
    stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    cwd=str(COMIFY_DIR),
)

try:
    # Wait for server
    for i in range(120):
        time.sleep(1)
        try:
            r = requests.get(f"{SERVER_URL}/history", timeout=2)
            if r.status_code == 200:
                print(f"Server ready after {i}s")
                break
        except:
            pass
    else:
        raise RuntimeError("Server didn't start")

    # Copy test image
    src = list(Path("cinematic_assets_v1/_real_photos").glob("*.jpg"))[0]
    dst = INPUT_DIR / "flux_test_input.png"
    shutil.copy2(src, dst)
    print(f"Input: {src.name} -> {dst.name} ({os.path.getsize(dst)//1024} KB)")

    # Build workflow
    workflow = {
        "1": {"class_type": "UnetLoaderGGUF", "inputs": {"unet_name": "flux1-dev-Q3_K_S.gguf"}},
        "2": {"class_type": "DualCLIPLoaderGGUF", "inputs": {"clip_name1": "clip_l.safetensors", "clip_name2": "t5xxl_fp8_e4m3fn.safetensors", "type": "flux"}},
        "3": {"class_type": "VAELoader", "inputs": {"vae_name": "ae.safetensors"}},
        "4": {"class_type": "LoadImage", "inputs": {"image": "flux_test_input.png"}},
        "5": {"class_type": "VAEEncode", "inputs": {"pixels": ["4", 0], "vae": ["3", 0]}},
        "6": {"class_type": "CLIPTextEncodeFlux", "inputs": {"clip": ["2", 0], "clip_l": prompt, "t5xxl": prompt, "guidance": 3.5}},
        "7": {"class_type": "CLIPTextEncodeFlux", "inputs": {"clip": ["2", 0], "clip_l": negative, "t5xxl": negative, "guidance": 3.5}},
        "8": {"class_type": "KSampler", "inputs": {"seed": 42, "steps": 20, "cfg": 1.0, "sampler_name": "euler", "scheduler": "sgm_uniform", "denoise": 0.75, "model": ["1", 0], "positive": ["6", 0], "negative": ["7", 0], "latent_image": ["5", 0]}},
        "9": {"class_type": "VAEDecode", "inputs": {"samples": ["8", 0], "vae": ["3", 0]}},
        "10": {"class_type": "SaveImage", "inputs": {"filename_prefix": "flux_test", "images": ["9", 0]}},
    }

    payload = {"prompt": workflow, "client_id": CLIENT_ID}
    print("Sending prompt...")
    t1 = time.time()

    r = requests.post(f"{SERVER_URL}/prompt", json=payload)
    r.raise_for_status()
    pid = r.json()["prompt_id"]
    print(f"Prompt ID: {pid}")

    # Wait for completion
    last_status = ""
    for i in range(600):
        time.sleep(1)
        hr = requests.get(f"{SERVER_URL}/history/{pid}", timeout=5)
        qr = requests.get(f"{SERVER_URL}/queue", timeout=5)
        queue_data = qr.json()
        running = queue_data.get("queue_running", [])
        pending = queue_data.get("queue_pending", [])

        elapsed = time.time() - t1
        status = f"  {elapsed:.0f}s - "
        if running:
            status += f"running ({len(running)} in queue)"
        elif pending:
            status += f"queued ({len(pending)} ahead)"
        else:
            status += "waiting..."
        if status != last_status:
            print(status)
            last_status = status

        if hr.status_code == 200 and hr.json():
            history = hr.json().get(pid, {})
            outputs = history.get("outputs", {})
            if outputs:
                for nid, no in outputs.items():
                    if "images" in no:
                        img = no["images"][0]
                        print(f"\nGot image: {img}")
                        # Download
                        params = urllib.parse.urlencode({"filename": img["filename"], "subfolder": img.get("subfolder",""), "type": "output"})
                        ir = requests.get(f"{SERVER_URL}/view?{params}", timeout=30)
                        out_path = Path("test_flux_comfyui_result.png")
                        with open(out_path, "wb") as f:
                            f.write(ir.content)
                        print(f"Saved: {out_path} ({os.path.getsize(out_path)//1024} KB)")
                        print(f"Total time: {elapsed:.1f}s")
                        raise SystemExit(0)
        # Check if no longer in queue and no result
        in_queue = any(pid in str(item) for item in running + pending)
        if not in_queue and not (hr.status_code == 200 and hr.json()):
            print("Prompt left queue without result")
            break
    else:
        print("TIMEOUT")

finally:
    proc.terminate()
    proc.wait()
    print("Server stopped")
