#!/usr/bin/env python3
"""
Download real football photos from Unsplash, then run img2img with DreamShaper 8
to transform each into the user's specified anime-cinematic style.
"""
import os, sys, time, json
from pathlib import Path

import requests
from PIL import Image
from diffusers import StableDiffusionImg2ImgPipeline, DPMSolverMultistepScheduler
import torch
import numpy as np

ROOT = Path(__file__).resolve().parent
ASSETS = ROOT / "cinematic_assets_v1"
TEMP = ASSETS / "_real_photos"
TEMP.mkdir(exist_ok=True)

W, H = 832, 480
MODEL_ID = "Lykon/dreamshaper-8"
device = "mps"

NEGATIVE = ("text, watermark, logo, signature, blurry, low quality, distorted, "
            "bad anatomy, extra limbs, ugly, deformed, disfigured, malformed, "
            "mutated, weird, low contrast, oversaturated, cropped, worst quality")

STYLE_APPENDIX = "semi-realistic anime illustration, cinematic golden hour lighting, warm summer atmosphere, detailed digital painting, soft painterly brush strokes, nostalgic youth vibe, high quality, sharp focus"

SCENES = [
    (0.0, 5.5, "01_empty_stadium_dusk.png",
     "World Cup stadium at dusk, empty pitch, floodlights golden glow, majestic architecture, warm nostalgic mood",
     "AjRH1LokgPc"),
    (5.5, 13.0, "02_player_tunnel_walk.png",
     "Players walking through stadium tunnel toward pitch, backlit silhouettes, dramatic light at end, anticipation, dynamic composition",
     "35I1TcXhBoo"),
    (13.0, 22.0, "03_boots_football_grass.png",
     "Close-up football boots on green grass, golden sunlight, detailed laces, football nearby, shallow depth of field, dewdrops sparkling",
     "oZbPeiSGIjA"),
    (22.0, 30.5, "04_crowd_flags_anthem.png",
     "Full stadium crowd during national anthem, thousands waving flags, mosaic colorful banners, sea of people, emotional moment, wide panoramic",
     "gxH8oap6YTs"),
    (30.5, 38.0, "05_city_lights_stadium.png",
     "Night aerial view city with stadium glowing center, night scene, city lights twinkling like stars, roads like arteries of light, epic scale",
     "muoPnOww170"),
    (38.0, 44.0, "06_fans_excited_young.png",
     "Diverse young fans cheering painted faces, flags draped, bright smiles, eyes full of hope, warm golden sunlight, multicultural",
     "Epol1XrDL8M"),
    (44.0, 50.5, "07_players_huddle_preparation.png",
     "Football players tight huddle before match, hands center, determination on faces, matching jerseys, warm sidelight stadium floodlights, dramatic shadows",
     "Cj4efbldlSk"),
    (50.5, 57.5, "08_team_huddle_motivation.png",
     "Coach speaking to team in circle, passionate expression, players listening, motivational moment, low-angle shot, tunnel background golden rim light",
     "ZGQyKZetkeM"),
    (57.5, 64.5, "09_fans_scarves_raised.png",
     "Stadium wide shot fans raising scarves in unison, colorful wave across stands, emotional collective moment, twilight sky",
     "lI9eifZXDwY"),
    (64.5, 72.5, "10_players_sprinting.png",
     "Dynamic action players sprinting across pitch, motion blur, grass flying golden light, intense faces, dramatic sidelight, speed and competition",
     "6QtDgNC3J74"),
    (72.5, 80.0, "11_goal_celebration.png",
     "Ecstatic goal celebration, player sliding knees arms wide, teammates running, stadium exploding joy, confetti like cherry blossoms",
     "FAZIDvA5jag"),
    (80.0, 89.0, "12_crowd_cheering_wave.png",
     "Mexican wave through stadium crowd, hands up sequence, joy and unity, colorful seats, emotional release, wide shot golden sky",
     "hphwHci8kMI"),
    (89.0, 96.5, "13_player_fist_pump.png",
     "Player celebrating fist pump toward sky, determined joyful expression, sweat on face, dramatic backlight, heroic pose",
     "onMIbTpAww4"),
    (96.5, 99.5, "14_moment_of_silence.png",
     "Player standing alone on pitch deep in thought, stadium soft focus background, calm before storm, contemplative",
     "3DTHHS6AFLE"),
    (99.5, 108.0, "15_diverse_fans_singing.png",
     "Multi-ethnic fans singing together in stands, arms around each other, tears of joy, unity through football",
     "SOYQCdTk8wk"),
    (108.0, 118.0, "16_kids_street_football.png",
     "Children playing football on grass field, sunset light, worn football, joy and passion, community gathering, nostalgic",
     "y_sf8j3K2ZY"),
    (118.0, 126.5, "17_player_determination.png",
     "Close-up footballer face, sweat drops glistening, intense eyes determined, stadium lights dramatic shadows, cinematic portrait",
     "oZbPeiSGIjA"),
    (126.5, 133.0, "18_flags_waving_national.png",
     "National flags waving in wind inside stadium, vibrant colors, nations side by side, symbol of unity and hope",
     "67BkVWIXq5s"),
    (133.0, 138.0, "19_night_stadium_glow.png",
     "Stadium glowing like jewel at night, floodlights warm light, dark city silhouette, starry sky, magical atmosphere",
     "0CDVSPYVsgU"),
    (138.0, 147.0, "20_action_pitch_dribble.png",
     "Close-up player dribbling past opponent, motion blur ball, intense moment, green grass white lines, dynamic diagonal composition",
     "DHkHzEsFlqo"),
    (147.0, 153.5, "21_victory_embrace.png",
     "Players embracing emotional victory hug after scoring, tears and sweat, genuine emotion, teammates piling on, raw joy",
     "FAZIDvA5jag"),
    (153.5, 162.0, "22_slow_motion_emotion.png",
     "Player kneeling after hard-fought match, head down emotional, stadium soft focus background, powerful human moment",
     "NpELykTsRl8"),
    (162.0, 170.0, "23_everybody_jump_stadium.png",
     "Full stadium crowd jumping celebration, arms raised pure euphoria, thousands suspended air, confetti like petals, epic scale",
     "dZJmfK-v7iU"),
    (170.0, 178.5, "24_fans_arms_up.png",
     "Close group fans arms raised high, phone lights like stars, joyful faces warm golden light, sense of belonging, community",
     "L_Z0Sb2xcj0"),
    (178.5, 183.5, "25_breather_midfield.png",
     "Quarter view pitch from midfield, players catching breath, calm before final push, stadium lights long shadows, atmospheric",
     "ky5fBgkdtY4"),
    (183.5, 191.0, "26_trophy_held_high.png",
     "World Cup trophy held high by player, golden gleaming confetti raining celebration, pure triumph, dramatic",
     "OwPyBkLKpQg"),
    (191.0, 199.0, "27_confetti_victory.png",
     "Explosion confetti team colors filling air, streamers, player arms outstretched, celebration climax, vibrant colors",
     "EXg79R5Jz34"),
    (199.0, 210.0, "28_team_trophy_celebration.png",
     "Full team celebration with trophy, players lifting together, group joy, cameras flashing like stars, gold silver confetti, triumphant",
     "ZGQyKZetkeM"),
    (210.0, 222.0, "29_sunset_stadium_glory.png",
     "Peaceful wide stadium at sunset after match, golden hour sky vibrant clouds, empty pitch match marks, flags waving, quiet glory, reflective",
     "3ofzJnCnTZY"),
    (222.0, 234.36, "30_night_fireworks_stadium.png",
     "Fireworks over stadium at night, colorful explosions, stadium silhouette, reflection on pitch, grand finale, celebratory",
     "i1KfzvgcgKc"),
]


def download_photo(photo_id: str, out_path: Path) -> bool:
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
        print(f"    Failed to download {photo_id}: {e}")
        return False


def load_image(path: Path, target_size=(W, H)) -> Image.Image:
    img = Image.open(path).convert("RGB")
    img = img.resize(target_size, Image.LANCZOS)
    return img


def load_pipeline():
    print("Loading DreamShaper 8 img2img pipeline...")
    t0 = time.time()

    scheduler = DPMSolverMultistepScheduler.from_pretrained(
        MODEL_ID,
        subfolder="scheduler",
        cache_dir=os.path.expanduser("~/.cache/huggingface"),
        algorithm_type="sde-dpmsolver++",
        solver_order=2,
        use_karras_sigmas=True,
    )

    pipe = StableDiffusionImg2ImgPipeline.from_pretrained(
        MODEL_ID,
        scheduler=scheduler,
        torch_dtype=torch.float32,
        cache_dir=os.path.expanduser("~/.cache/huggingface"),
        safety_checker=None,
        low_cpu_mem_usage=False,
    )
    pipe = pipe.to(device)

    if hasattr(pipe, "enable_attention_slicing"):
        pipe.enable_attention_slicing()

    print(f"  Pipeline loaded in {time.time()-t0:.1f}s")
    return pipe


def main():
    # Step 1: Download all real photos
    print("=" * 60)
    print("Step 1: Downloading real football photos from Unsplash")
    print("=" * 60)

    photo_ids = list(dict.fromkeys([s[4] for s in SCENES]))
    photo_map = {}
    for pid in photo_ids:
        out_path = TEMP / f"{pid}.jpg"
        ok = download_photo(pid, out_path)
        photo_map[pid] = out_path if ok else None

    existing_map = {}
    for s in SCENES:
        fname = s[2]
        existing_map[fname] = ASSETS / fname

    # Step 2: Load pipeline
    pipe = load_pipeline()

    # Step 3: Run img2img for each scene
    print("\n" + "=" * 60)
    print("Step 2: Running img2img transformation")
    print("=" * 60)

    for idx, (start, end, fname, scene_prompt, photo_id) in enumerate(SCENES):
        out_path = ASSETS / fname

        if out_path.exists():
            print(f"[{idx+1}/30] SKIP (exists): {fname}")
            continue

        photo_path = photo_map.get(photo_id)
        if photo_path and photo_path.exists():
            init_img = load_image(photo_path)
            use_fallback = False
        else:
            print(f"  [WARN] No real photo for {fname}, using existing AI image as fallback")
            use_fallback = True
            if existing_map.get(fname, None) and existing_map[fname].exists():
                init_img = load_image(existing_map[fname])
            else:
                init_img = Image.new("RGB", (W, H), (40, 40, 60))

        final_prompt = f"{scene_prompt}, {STYLE_APPENDIX}"
        denoise = 0.70 if not use_fallback else 0.78
        steps = 28 if not use_fallback else 30

        print(f"[{idx+1}/30] Transforming: {fname}")
        print(f"  Denoising: {denoise}, Steps: {steps}")
        t1 = time.time()

        gen = torch.Generator(device=device)
        seed = hash(fname + str(start) + str(idx)) % (2**31)
        gen.manual_seed(seed)

        result = pipe(
            final_prompt,
            negative_prompt=NEGATIVE,
            image=init_img,
            num_inference_steps=steps,
            guidance_scale=7.5,
            strength=denoise,
            generator=gen,
        )
        img = result.images[0]
        img.save(out_path, quality=95)
        elapsed = time.time() - t1
        print(f"  -> Saved {fname} in {elapsed:.1f}s")

    print(f"\nDone! All images in {ASSETS}")


if __name__ == "__main__":
    main()
