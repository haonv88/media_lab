#!/usr/bin/env python3
"""Generate all 30 film images via ComfyUI API — watches output dir for results."""
import json, os, sys, time, uuid, subprocess, atexit, io
from pathlib import Path
from urllib import request as urllib_request
from urllib.parse import urlencode

from PIL import Image

COMFYUI_DIR = Path("/Users/hao/projects/ComfyUI")
VENV_PYTHON = COMFYUI_DIR / "venv" / "bin" / "python"
MAIN_PY = COMFYUI_DIR / "main.py"
CKPT_NAME = "Realistic_Vision_V6.0_NV_B1_fp16.safetensors"
SERVER_ADDR = "127.0.0.1:8188"
W, H = 832, 480
OUTPUT_DIR = COMFYUI_DIR / "output"
NEGATIVE = (
    "text, watermark, logo, signature, "
    "blurry, low quality, worst quality, low resolution, "
    "distorted face, deformed face, bad face, asymmetrical face, "
    "bad eyes, crossed eyes, lazy eye, malformed eyes, "
    "bad mouth, bad teeth, extra teeth, open mouth, "
    "bad anatomy, ugly, deformed, extra limbs, missing limbs, "
    "mutated, disfigured, gross proportions, "
    "cartoon, anime, illustration, painting, 3D render, cgi, "
    "oversaturated, low contrast, washed out, "
    "grainy, noisy, jpeg artifacts, compression artifacts"
)

FILENAME_TO_PHOTO_ID = {
    "01_empty_stadium_dawn.png": "AjRH1LokgPc",
    "02_fan_walking_tunnel.png": "35I1TcXhBoo",
    "03_boots_on_grass.png": "oZbPeiSGIjA",
    "04_national_anthem_crowd.png": "gxH8oap6YTs",
    "05_city_stadium_aerial_night.png": "muoPnOww170",
    "06_young_fans_painted_faces.png": "Epol1XrDL8M",
    "07_team_huddle_circle.png": "Cj4efbldlSk",
    "08_coach_speech_huddle.png": "ZGQyKZetkeM",
    "09_scarves_raised_stadium.png": "lI9eifZXDwY",
    "10_players_sprinting_action.png": "6QtDgNC3J74",
    "11_goal_celebration_slide.png": "FAZIDvA5jag",
    "12_mexican_wave_crowd.png": "hphwHci8kMI",
    "13_player_fist_pump_sky.png": "onMIbTpAww4",
    "14_solitary_reflection.png": "3DTHHS6AFLE",
    "15_fans_singing_together.png": "SOYQCdTk8wk",
    "16_kids_street_football.png": "y_sf8j3K2ZY",
    "17_player_closeup_grit.png": "oZbPeiSGIjA",
    "18_flags_waving_wind.png": "67BkVWIXq5s",
    "19_stadium_glowing_night.png": "0CDVSPYVsgU",
    "20_dribble_past_opponent.png": "DHkHzEsFlqo",
    "21_goal_victory_embrace.png": "FAZIDvA5jag",
    "22_player_kneeling_emotion.png": "NpELykTsRl8",
    "23_crowd_jumping_euphoria.png": "dZJmfK-v7iU",
    "24_fans_phone_lights.png": "L_Z0Sb2xcj0",
    "25_midfield_breather.png": "ky5fBgkdtY4",
    "26_trophy_held_high.png": "OwPyBkLKpQg",
    "27_confetti_explosion.png": "EXg79R5Jz34",
    "28_team_trophy_lift.png": "ZGQyKZetkeM",
    "29_sunset_stadium_empty.png": "3ofzJnCnTZY",
    "30_night_fireworks_finale.png": "i1KfzvgcgKc",
}

comfy_process = None
CLIENT_ID = str(uuid.uuid4())


def build_workflow(photo_id: str, prompt: str, seed: int):
    return {
        "4": {"class_type": "CheckpointLoaderSimple", "inputs": {"ckpt_name": CKPT_NAME}},
        "10": {"class_type": "LoadImage", "inputs": {"image": f"{photo_id}.jpg"}},
        "11": {"class_type": "VAEEncode", "inputs": {"vae": ["4", 2], "pixels": ["10", 0]}},
        "6": {"class_type": "CLIPTextEncode", "inputs": {"clip": ["4", 1], "text": prompt}},
        "7": {"class_type": "CLIPTextEncode", "inputs": {"clip": ["4", 1], "text": NEGATIVE}},
        "3": {
            "class_type": "KSampler",
            "inputs": {
                "cfg": 6.0, "denoise": 0.38, "latent_image": ["11", 0],
                "model": ["4", 0], "positive": ["6", 0], "negative": ["7", 0],
                "sampler_name": "dpmpp_2m", "scheduler": "karras",
                "seed": seed, "steps": 35,
            },
        },
        "8": {"class_type": "VAEDecode", "inputs": {"samples": ["3", 0], "vae": ["4", 2]}},
        "9": {"class_type": "SaveImage", "inputs": {"filename_prefix": "cv", "images": ["8", 0]}},
    }


def start_comfy():
    global comfy_process
    cmd = [
        str(VENV_PYTHON), str(MAIN_PY),
        "--listen",
        "--use-pytorch-cross-attention",
        "--fp16-unet",
        "--fp32-vae",
    ]
    comfy_process = subprocess.Popen(
        cmd, cwd=str(COMFYUI_DIR),
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )
    print("Starting ComfyUI...")
    for i in range(60):
        time.sleep(1)
        try:
            urllib_request.urlopen(f"http://{SERVER_ADDR}/system_stats", timeout=2)
            print("  Ready!")
            return
        except Exception:
            if i % 10 == 9:
                print(f"  waiting {i+1}s...")
    raise RuntimeError("ComfyUI didn't start")


def stop_comfy():
    global comfy_process
    if comfy_process:
        comfy_process.terminate()
        try:
            comfy_process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            comfy_process.kill()
        comfy_process = None


def queue_prompt(workflow):
    prompt_id = str(uuid.uuid4())
    p = {"prompt": workflow, "client_id": CLIENT_ID, "prompt_id": prompt_id}
    data = json.dumps(p).encode("utf-8")
    req = urllib_request.Request(f"http://{SERVER_ADDR}/prompt", data=data)
    resp = json.loads(urllib_request.urlopen(req, timeout=30).read())
    if resp.get("node_errors"):
        errs = resp["node_errors"]
        if any(v for v in errs.values()):
            print(f"  node errors: {errs}")
    return prompt_id


def wait_for_output(prompt_id, timeout=120):
    """Watch output dir for new .png files. Returns the new file."""
    before = set(OUTPUT_DIR.glob("cv_*.png"))
    deadline = time.time() + timeout
    while time.time() < deadline:
        time.sleep(2)
        after = set(OUTPUT_DIR.glob("cv_*.png"))
        new_files = after - before
        if new_files:
            return max(new_files, key=lambda f: f.stat().st_mtime)
        # Also check if server is still alive
        try:
            urllib_request.urlopen(f"http://{SERVER_ADDR}/queue", timeout=5)
        except Exception:
            raise RuntimeError("ComfyUI server died")
    return None


def main():
    ROOT = Path(__file__).resolve().parent
    ASSETS = ROOT / "cinematic_assets_v1"
    ASSETS.mkdir(exist_ok=True)

    import importlib.util
    spec = importlib.util.spec_from_file_location(
        "prompts", str(ROOT / "image_prompts_v2_photorealistic.py")
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    SCENES = mod.SCENES

    # Clean old output files
    for f in OUTPUT_DIR.glob("cv_*.png"):
        f.unlink(missing_ok=True)

    atexit.register(stop_comfy)
    start_comfy()

    for idx, (start, end, fname, prompt) in enumerate(SCENES):
        out_path = ASSETS / fname
        photo_id = FILENAME_TO_PHOTO_ID.get(fname)
        if not photo_id:
            print(f"[{idx+1}/30] Skip {fname}: no photo ID")
            continue

        seed = hash(fname + "rv6") % (2**31)
        workflow = build_workflow(photo_id, prompt, seed)

        print(f"[{idx+1}/30] {fname}...", end="", flush=True)
        t1 = time.time()
        try:
            pid = queue_prompt(workflow)
            out_file = wait_for_output(pid, timeout=180)
            if out_file:
                img = Image.open(out_file).resize((W, H), Image.LANCZOS)
                img.save(str(out_path), quality=95)
                out_file.unlink()
                print(f" {time.time()-t1:.0f}s")
            else:
                print(" TIMEOUT")
        except Exception as e:
            print(f" ERROR: {e}")
            # If server crashed, restart
            stop_comfy()
            time.sleep(2)
            start_comfy()

    stop_comfy()
    print(f"\nDone! Images in {ASSETS}")


if __name__ == "__main__":
    main()
