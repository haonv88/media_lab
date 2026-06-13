#!/usr/bin/env python3
"""
Regenerate all 30 images with photorealistic cinematic style via img2img.
Uses real photo bases from _real_photos/.
"""
import os, sys, time, importlib.util
from pathlib import Path

import requests
from PIL import Image
from diffusers import StableDiffusionImg2ImgPipeline, DPMSolverMultistepScheduler
import torch

spec = importlib.util.spec_from_file_location(
    "prompts", os.path.join(os.path.dirname(__file__), "image_prompts_v2_photorealistic.py")
)
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
SCENES = mod.SCENES

ROOT = Path(__file__).resolve().parent
ASSETS = ROOT / "cinematic_assets_v1"
TEMP = ASSETS / "_real_photos"
TEMP.mkdir(exist_ok=True)

W, H = 832, 480
MODEL_ID = "SG161222/Realistic_Vision_V6.0_B1_noVAE"
CKPT_PATH = os.path.expanduser("~/projects/ComfyUI/models/checkpoints/Realistic_Vision_V6.0_NV_B1_fp16.safetensors")
device = "mps"
# Use DreamShaper 8 as fallback (already cached, works reliably)
FALLBACK_MODEL = "Lykon/dreamshaper-8"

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

# Map filenames to their Unsplash photo IDs (same as before)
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


def download_missing(photo_id: str, out_path: Path) -> bool:
    if out_path.exists() and out_path.stat().st_size > 10000:
        return True
    url = f"https://unsplash.com/photos/{photo_id}/download?w=1920"
    try:
        r = requests.get(url, timeout=30)
        r.raise_for_status()
        with open(out_path, "wb") as f:
            f.write(r.content)
        print(f"    Downloaded {out_path.name} ({len(r.content)//1024}KB)")
        return True
    except Exception as e:
        print(f"    Failed {photo_id}: {e}")
        return False


def load_pipeline():
    model_name = "Realistic Vision V6.0"
    t0 = time.time()
    scheduler = DPMSolverMultistepScheduler.from_pretrained(
        "runwayml/stable-diffusion-v1-5", subfolder="scheduler",
        cache_dir=os.path.expanduser("~/.cache/huggingface"),
        algorithm_type="sde-dpmsolver++", solver_order=2, use_karras_sigmas=True)
    # Try loading the model, fall back to DreamShaper if it fails
    pipe = None
    for attempt, (mid, label) in enumerate([
        (MODEL_ID, "Realistic Vision V6.0"),
        (FALLBACK_MODEL, "DreamShaper 8"),
    ]):
        try:
            print(f"Loading {label}...")
            pipe = StableDiffusionImg2ImgPipeline.from_pretrained(
                mid, scheduler=scheduler, torch_dtype=torch.float32,
                cache_dir=os.path.expanduser("~/.cache/huggingface"),
                safety_checker=None, low_cpu_mem_usage=False)
            model_name = label
            break
        except Exception as e:
            print(f"  {label} failed: {e}")
            continue
    if pipe is None:
        raise RuntimeError("No model could be loaded")
    pipe = pipe.to(device)
    pipe.enable_attention_slicing()
    print(f"  {model_name} loaded in {time.time()-t0:.1f}s")
    return pipe, model_name


def main():
    # Ensure all photo bases exist
    print("Checking photo bases...")
    for idx, (_, _, fname, _) in enumerate(SCENES):
        pid = FILENAME_TO_PHOTO_ID.get(fname)
        if pid:
            download_missing(pid, TEMP / f"{pid}.jpg")

    pipe, model_name = load_pipeline()

    for idx, (start, end, fname, prompt) in enumerate(SCENES):
        out_path = ASSETS / fname
        photo_id = FILENAME_TO_PHOTO_ID.get(fname)

        if photo_id:
            photo_path = TEMP / f"{photo_id}.jpg"
            if photo_path.exists():
                init_img = Image.open(photo_path).convert("RGB").resize((W, H), Image.LANCZOS)
            else:
                init_img = Image.new("RGB", (W, H), (40, 40, 60))
        else:
            init_img = Image.new("RGB", (W, H), (40, 40, 60))

        print(f"[{idx+1}/30] {model_name}: {fname}")
        t1 = time.time()

        gen = torch.Generator(device=device)
        seed = hash(fname + "rv6") % (2**31)
        gen.manual_seed(seed)

        result = pipe(
            prompt,
            negative_prompt=NEGATIVE,
            image=init_img,
            num_inference_steps=35,
            guidance_scale=6.0,
            strength=0.38,
            generator=gen,
        )
        img = result.images[0]
        img.save(out_path, quality=95)
        elapsed = time.time() - t1
        print(f"  -> {fname} in {elapsed:.1f}s")

    print(f"\nDone! ({model_name}) Images in {ASSETS}")


if __name__ == "__main__":
    main()
