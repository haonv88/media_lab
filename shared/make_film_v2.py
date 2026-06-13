#!/usr/bin/env python3
"""
make_film_v2.py — Cinematic short film renderer with narrative storyline.

3 Acts:
  Act 1: THE DREAM  (0:00–1:14)
  Act 2: THE BATTLE (1:14–3:06)
  Act 3: THE GLORY  (3:06–3:54)
"""
from __future__ import annotations

import json, math, subprocess
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont


ROOT = Path(__file__).resolve().parent
TIMINGS = ROOT / "word_timings_auto.json"
LYRICS = ROOT / "lyrics.txt"
ASSETS = ROOT / "cinematic_assets_v1"
OUT_DIR = ROOT / "cinematic_build"
OUT_DIR.mkdir(exist_ok=True)

W, H = 1920, 1080
FPS = 24
DURATION = 234.36
TOTAL_FRAMES = int(math.ceil(DURATION * FPS))
MAX_HOLD = 4.0

VIDEO_ONLY = OUT_DIR / "tonight_we_run_film_v2_video_only.mp4"
FINAL = ROOT / "tonight_we_run_film_v2.mp4"

FONT_REG = "/System/Library/Fonts/Supplemental/Arial.ttf"
FONT_BOLD = "/System/Library/Fonts/Supplemental/Arial Bold.ttf"

# --- Letterbox (2.35:1 cinematic) ---
ACTIVE_H = int(W / 2.35)
LETTERBOX_TOP = (H - ACTIVE_H) // 2
LETTERBOX_BOTTOM = H - LETTERBOX_TOP

FONT_SIZE = 60
FONT_SIZE_CHORUS = 72
NEXT_FONT_SIZE = 40
SUNG = (255, 212, 56)
UNSUNG = (255, 255, 255)
NEXT = (235, 235, 235)
SHADOW = [(-2, -2), (-2, 2), (2, -2), (2, 2)]

TITLE_FONT_SIZE = 112
DEDICATION_FONT_SIZE = 56
INTERTITLE_FONT_SIZE = 80

CHORUS_KEYS = ("chorus", "điệp khúc", "diep khuc", "hook", "refrain")

# --- Scene definitions with camera moves ---
# (start, end, filename, cam_type, cam_param)
# cam_type: "static", "push_in", "pull_out", "pan_left", "pan_right", "pan_up", "pan_down", "tilt_up", "track_right", "orbit"
CAM_SLOW = 0.3  # fraction of move completed over scene

SCENES = [
    (0.0,    5.5,    "01_empty_stadium_dawn.png",     "push_in",    0.25),
    (5.5,    13.0,   "02_fan_walking_tunnel.png",     "push_in",    0.20),
    (13.0,   22.0,   "03_boots_on_grass.png",         "static",     0.00),
    (22.0,   30.5,   "04_national_anthem_crowd.png",  "pan_right",  0.15),
    (30.5,   38.0,   "05_city_stadium_aerial_night.png","pull_out",  0.20),
    (38.0,   44.0,   "06_young_fans_painted_faces.png","push_in",    0.20),
    (44.0,   50.5,   "07_team_huddle_circle.png",     "orbit",      0.10),
    (50.5,   57.5,   "08_coach_speech_huddle.png",    "push_in",    0.20),
    (57.5,   64.5,   "09_scarves_raised_stadium.png", "pan_up",     0.15),
    (64.5,   72.5,   "10_players_sprinting_action.png","track_right",0.25),
    (72.5,   80.0,   "11_goal_celebration_slide.png", "push_in",    0.30),
    (80.0,   89.0,   "12_mexican_wave_crowd.png",     "pan_right",  0.20),
    (89.0,   96.5,   "13_player_fist_pump_sky.png",   "push_in",    0.25),
    (96.5,   99.5,   "14_solitary_reflection.png",    "static",     0.00),
    (99.5,   108.0,  "15_fans_singing_together.png",  "push_in",    0.20),
    (108.0,  118.0,  "16_kids_street_football.png",   "pan_down",   0.15),
    (118.0,  126.5,  "17_player_closeup_grit.png",    "push_in",    0.30),
    (126.5,  133.0,  "18_flags_waving_wind.png",      "pan_up",     0.25),
    (133.0,  138.0,  "19_stadium_glowing_night.png",  "push_in",    0.20),
    (138.0,  147.0,  "20_dribble_past_opponent.png",  "track_right",0.25),
    (147.0,  153.5,  "21_goal_victory_embrace.png",   "push_in",    0.20),
    (153.5,  162.0,  "22_player_kneeling_emotion.png","pan_down",   0.20),
    (162.0,  170.0,  "23_crowd_jumping_euphoria.png", "tilt_up",    0.20),
    (170.0,  178.5,  "24_fans_phone_lights.png",      "push_in",    0.25),
    (178.5,  183.5,  "25_midfield_breather.png",      "static",     0.00),
    (183.5,  191.0,  "26_trophy_held_high.png",       "push_in",    0.30),
    (191.0,  199.0,  "27_confetti_explosion.png",     "pan_right",  0.20),
    (199.0,  210.0,  "28_team_trophy_lift.png",       "pull_out",   0.20),
    (210.0,  222.0,  "29_sunset_stadium_empty.png",   "pull_out",   0.25),
    (222.0,  DURATION, "30_night_fireworks_finale.png","tilt_up",   0.30),
]

# --- Narrative intertitles ---
INTERTITLES = [
    (0.6,  2.0, "World Cup 2026", 1.0),
    (0.6,  2.0, "A journey begins...", 0.0),
    (96.0, 99.5, "One moment.", 0.5),
    (100.0, 103.0, "One chance.", 0.0),
    (160.0, 163.0, "Tonight...", 0.5),
    (164.0, 167.0, "We run.", 0.0),
    (228.0, 234.36, "For everyone who dared to dream.", 0.5),
]


def ease(x: float) -> float:
    x = max(0.0, min(1.0, x))
    return x * x * (3.0 - 2.0 * x)


def fit_cover(img: Image.Image, size: tuple[int, int]) -> Image.Image:
    iw, ih = img.size
    tw, th = size
    scale = max(tw / iw, th / ih)
    resized = img.resize((int(iw * scale) + 2, int(ih * scale) + 2), Image.Resampling.LANCZOS)
    x = (resized.width - tw) // 2
    y = (resized.height - th) // 2
    return resized.crop((x, y, x + tw, y + th))


def load_assets() -> dict[str, Image.Image]:
    stills: dict[str, Image.Image] = {}
    for _s, _e, name, _ct, _cp in SCENES:
        if name in stills:
            continue
        p = ASSETS / name
        if not p.exists():
            print(f"  [WARN] missing: {name}, placeholder")
            stills[name] = Image.new("RGB", (2304, 1296), (20, 30, 50))
            continue
        img = Image.open(p).convert("RGB")
        stills[name] = fit_cover(img, (2304, 1296))
    return stills


def load_timings() -> list[dict]:
    with open(TIMINGS) as f:
        return json.load(f)


def load_sections() -> list[str]:
    secs, cur = [], ""
    for ln in open(LYRICS, encoding="utf-8"):
        s = ln.strip()
        if not s:
            continue
        core = s.strip("*").strip()
        if core.startswith("[") and core.endswith("]"):
            cur = core[1:-1].strip().lower()
            continue
        secs.append(cur)
    return secs


def is_chorus(sec: str) -> bool:
    sec = (sec or "").lower()
    return any(k in sec for k in CHORUS_KEYS)


def scene_at(t: float) -> tuple[int, list]:
    for idx, (s, e, *_) in enumerate(SCENES):
        if s <= t < e:
            return idx, list(SCENES[idx])
    return len(SCENES) - 1, list(SCENES[-1])


def compute_camera_frame(t: float, img: Image.Image, scene_def: list) -> Image.Image:
    """Apply Ken Burns camera movement to extract 1920x1080 from 2304x1296."""
    s, e, _name, cam_type, cam_param = scene_def
    img_w, img_h = img.size  # 2304x1296
    out_w, out_h = 1920, 1080

    # Maximum crop window (no movement): center
    max_dx = (img_w - out_w) // 2  # 192
    max_dy = (img_h - out_h) // 2  # 108

    # Scene progress
    dur = e - s
    prog = (t - s) / dur if dur > 0 else 0.0
    prog = max(0.0, min(1.0, prog))
    ep = ease(prog)

    # Base crop: centered
    cx, cy = img_w // 2, img_h // 2

    if cam_type == "static":
        x0 = cx - out_w // 2
        y0 = cy - out_h // 2

    elif cam_type == "push_in":
        # Start zoomed out, end zoomed in (smaller crop window)
        zoom_range = cam_param * 0.5  # fraction of image to crop
        crop_w = out_w * (1.0 - zoom_range * ep)
        crop_h = out_h * (1.0 - zoom_range * ep)
        crop_w = max(crop_w, out_w)
        crop_h = max(crop_h, out_h)
        x0 = cx - crop_w // 2
        y0 = cy - crop_h // 2
        # Resize crop to output
        cropped = img.crop((int(x0), int(y0), int(x0 + crop_w), int(y0 + crop_h)))
        return cropped.resize((out_w, out_h), Image.LANCZOS)

    elif cam_type == "pull_out":
        zoom_range = cam_param * 0.5
        crop_w = out_w * (1.0 - zoom_range * (1.0 - ep))
        crop_h = out_h * (1.0 - zoom_range * (1.0 - ep))
        crop_w = max(crop_w, out_w)
        crop_h = max(crop_h, out_h)
        x0 = cx - crop_w // 2
        y0 = cy - crop_h // 2
        cropped = img.crop((int(x0), int(y0), int(x0 + crop_w), int(y0 + crop_h)))
        return cropped.resize((out_w, out_h), Image.LANCZOS)

    elif cam_type == "pan_right":
        shift = -max_dx + 2 * max_dx * ep  # -max_dx to +max_dx
        x0 = cx - out_w // 2 + int(shift)
        y0 = cy - out_h // 2

    elif cam_type == "pan_left":
        shift = max_dx - 2 * max_dx * ep
        x0 = cx - out_w // 2 + int(shift)
        y0 = cy - out_h // 2

    elif cam_type == "pan_up":
        shift = max_dy - 2 * max_dy * ep
        x0 = cx - out_w // 2
        y0 = cy - out_h // 2 + int(shift)

    elif cam_type == "pan_down":
        shift = -max_dy + 2 * max_dy * ep
        x0 = cx - out_w // 2
        y0 = cy - out_h // 2 + int(shift)

    elif cam_type == "tilt_up":
        shift = max_dy - 2 * max_dy * ep
        x0 = cx - out_w // 2
        y0 = cy - out_h // 2 + int(shift)

    elif cam_type == "track_right":
        shift = -max_dx * 0.5 + max_dx * ep
        x0 = cx - out_w // 2 + int(shift)
        y0 = cy - out_h // 2

    elif cam_type == "orbit":
        # Slight circular motion
        angle = ep * math.pi * 0.3
        rx = max_dx * 0.3
        ry = max_dy * 0.3
        shift_x = int(rx * math.sin(angle))
        shift_y = int(ry * (1.0 - math.cos(angle)))
        x0 = cx - out_w // 2 + shift_x
        y0 = cy - out_h // 2 + shift_y

    else:
        x0 = cx - out_w // 2
        y0 = cy - out_h // 2

    # Clamp
    x0 = max(0, min(x0, img_w - out_w))
    y0 = max(0, min(y0, img_h - out_h))
    return img.crop((x0, y0, x0 + out_w, y0 + out_h))


def render_intertitle(t: float, od: ImageDraw.Draw, fonts: dict) -> None:
    for i_start, i_end, text, y_frac in INTERTITLES:
        if i_start <= t < i_end:
            dur = i_end - i_start
            fade = 0.3
            prog = (t - i_start) / dur
            if prog < fade:
                a = prog / fade
            elif prog > 1.0 - fade:
                a = (1.0 - prog) / fade
            else:
                a = 1.0
            if a <= 0:
                continue

            ft = fonts.get(INTERTITLE_FONT_SIZE)
            if not ft:
                ft = ImageFont.truetype(FONT_BOLD, INTERTITLE_FONT_SIZE)
                fonts[INTERTITLE_FONT_SIZE] = ft

            bbox = od.textbbox((0, 0), text, font=ft)
            tw = bbox[2] - bbox[0]
            tx = W // 2 - tw // 2
            ty = int(LETTERBOX_TOP + ACTIVE_H * y_frac)

            # Glow effect
            for dx, dy in [(-3,-3),(-3,3),(3,-3),(3,3)]:
                od.text((tx + dx, ty + dy), text, font=ft,
                        fill=(0, 0, 0, int(180 * a)))
            # Main text
            od.text((tx, ty), text, font=ft,
                    fill=(255, 255, 255, int(255 * a)))

            break


def add_film_grain(frame: np.ndarray, intensity: float = 0.02) -> np.ndarray:
    """Add subtle film grain."""
    if intensity <= 0:
        return frame
    noise = np.random.randint(0, 256, frame.shape[:2], dtype=np.uint8)
    noise = np.stack([noise] * 3, axis=2).astype(np.float32)
    noise = (noise - 128) * intensity
    result = frame.astype(np.float32) + noise
    return np.clip(result, 0, 255).astype(np.uint8)


def draw_letterbox(frame: Image.Image) -> Image.Image:
    """Draw cinematic letterbox bars."""
    draw = ImageDraw.Draw(frame)
    if LETTERBOX_TOP > 0:
        draw.rectangle([(0, 0), (W, LETTERBOX_TOP)], fill=(0, 0, 0))
        draw.rectangle([(0, LETTERBOX_BOTTOM), (W, H)], fill=(0, 0, 0))
    return frame


def main():
    print("Loading assets...")
    stills = load_assets()
    print(f"  {len(stills)} unique scenes loaded")

    print("Loading timings...")
    lines = load_timings()
    secs = load_sections()
    for L, sec in zip(lines, secs):
        L.setdefault("section", sec)

    sung = [L for L in lines if L["words"]]
    wins = []
    for i, L in enumerate(sung):
        s = L["words"][0]["chars"][0]["start"]
        last_w = L["words"][-1]
        last_end = last_w["chars"][-1]["end"]
        nxt = sung[i + 1]["words"][0]["chars"][0]["start"] if i + 1 < len(sung) else None
        e = min(nxt, last_end + MAX_HOLD) if nxt else last_end + MAX_HOLD
        entries = [(w["text"], [(c["char"], c["start"], c["end"]) for c in w["chars"]]) for w in L["words"]]
        emph = is_chorus(L.get("section", ""))
        next_text = sung[i + 1]["text"].strip() if i + 1 < len(sung) else None
        wins.append((s, e, entries, emph, next_text))
    if wins:
        wins[-1] = (wins[-1][0], DURATION, wins[-1][2], wins[-1][3], wins[-1][4])

    print(f"Rendering {TOTAL_FRAMES} frames ({DURATION:.1f}s @ {FPS}fps)...")

    fonts = {}
    def get_font(sz):
        if sz not in fonts:
            fonts[sz] = ImageFont.truetype(FONT_REG, sz)
        return fonts[sz]

    f_title = get_font(TITLE_FONT_SIZE)

    title = "Tonight We Run"
    dedication = None
    ded_path = ROOT / "dedication.txt"
    if ded_path.exists():
        for ln in open(ded_path):
            if ln.strip():
                dedication = ln.strip()
                break

    first_lyric = wins[0][0] if wins else DURATION
    show_title = first_lyric >= 3.0
    t_in0, t_in1 = 1.5, 3.0
    t_out1 = max(t_in1 + 1.5, first_lyric - 0.7)
    t_out0 = t_out1 - 1.2

    video = cv2.VideoWriter(str(VIDEO_ONLY), cv2.VideoWriter_fourcc(*'avc1'), FPS, (W, H))

    lr = 0
    for fi in range(TOTAL_FRAMES):
        t = fi / FPS

        # Get current scene and apply camera movement
        idx, scene_def = scene_at(t)
        _, _, name, _, _ = scene_def
        bg_full = stills[name]
        bg_frame = compute_camera_frame(t, bg_full, scene_def)
        bg_frame = bg_frame.convert("RGBA")

        ov = Image.new("RGBA", (W, H), (0, 0, 0, 0))
        od = ImageDraw.Draw(ov)

        # Gradient overlay at bottom for subtitle readability
        for i in range(560, H):
            a = int(200 * (1 - (H - i) / (H - 560)))
            od.rectangle([(0, i), (W, i + 1)], fill=(0, 0, 0, max(0, min(a, 200))))

        # Lyrics subtitles
        li = -1
        for l_idx, (ws, we, _entries, _emph, _nxt) in enumerate(wins):
            if ws <= t < we:
                li = l_idx
                break

        if show_title and t < first_lyric:
            if t < t_in0:
                a = 0.0
            elif t < t_in1:
                a = (t - t_in0) / (t_in1 - t_in0)
            elif t < t_out0:
                a = 1.0
            elif t < t_out1:
                a = 1.0 - (t - t_out0) / (t_out1 - t_out0)
            else:
                a = 0.0
            if a > 0:
                bbox = od.textbbox((0, 0), title, font=f_title)
                tw = bbox[2] - bbox[0]
                tx = W // 2 - tw // 2
                ty = H // 2 - 80
                for dx, dy in SHADOW:
                    od.text((tx + dx, ty + dy), title, font=f_title,
                            fill=(0, 0, 0, int(200 * a)))
                od.text((tx, ty), title, font=f_title,
                        fill=(255, 220, 180, int(255 * a)))

                sub = "A World Cup Story"
                sf = get_font(48)
                bbox2 = od.textbbox((0, 0), sub, font=sf)
                sw = bbox2[2] - bbox2[0]
                sx = W // 2 - sw // 2
                sy = H // 2 + 20
                for dx, dy in SHADOW:
                    od.text((sx + dx, sy + dy), sub, font=sf,
                            fill=(0, 0, 0, int(160 * a)))
                od.text((sx, sy), sub, font=sf,
                        fill=(255, 200, 100, int(200 * a)))

        if li >= 0:
            ws, we, entries, emph, next_text = wins[li]
            fl = get_font(FONT_SIZE_CHORUS if emph else FONT_SIZE)
            m_a, m_d = fl.getmetrics()
            ch_h = m_a + m_d + 16

            line_text = " ".join(e[0] for e in entries)
            bbox = od.textbbox((0, 0), line_text, font=fl)
            line_w = bbox[2] - bbox[0]
            lx = W // 2 - line_w // 2
            yp = H - 220

            if emph:
                halo = Image.new("RGBA", (W, H), (0, 0, 0, 0))
                hd = ImageDraw.Draw(halo)
                hd.text((lx + 3, yp - 5), line_text, font=fl,
                        fill=(255, 200, 90, 255))
                halo = halo.filter(ImageFilter.GaussianBlur(9))
                halo.putalpha(halo.split()[3].point(lambda v: int(v * 0.4)))
                ov.alpha_composite(halo)

            cx = lx
            for word, cts in entries:
                for ch, cs, ce in cts:
                    cdur = ce - cs
                    prog = max(0.0, min(1.0, (t - cs) / cdur)) if cdur > 0 else (1.0 if t >= ce else 0.0)
                    cw = od.textlength(ch, font=fl)
                    cwi = max(int(cw) + 6, 1)
                    img = Image.new("RGBA", (cwi, ch_h), (0, 0, 0, 0))
                    cd = ImageDraw.Draw(img)
                    for dx, dy in SHADOW:
                        cd.text((dx + 3, dy), ch, fill=(0, 0, 0, 200), font=fl)
                    if prog >= 1.0:
                        cd.text((3, 0), ch, fill=SUNG, font=fl)
                    elif prog <= 0.0:
                        cd.text((3, 0), ch, fill=(255, 255, 255), font=fl)
                    else:
                        cd.text((3, 0), ch, fill=(255, 255, 255), font=fl)
                        mask = img.split()[3]
                        si = Image.new("RGBA", (cwi, ch_h), (0, 0, 0, 0))
                        sd = ImageDraw.Draw(si)
                        for dx, dy in SHADOW:
                            sd.text((dx + 3, dy), ch, fill=(0, 0, 0, 200), font=fl)
                        sd.text((3, 0), ch, fill=SUNG, font=fl)
                        sx_px = int(cwi * prog)
                        sweep = Image.new("L", (cwi, ch_h), 0)
                        if sx_px > 0:
                            ImageDraw.Draw(sweep).rectangle([(0, 0), (sx_px, ch_h)], fill=255)
                        comb = Image.fromarray(
                            np.minimum(np.array(mask, np.uint8), np.array(sweep, np.uint8)), "L"
                        )
                        si.putalpha(comb)
                        img.alpha_composite(si)
                    ov.paste(img, (int(cx - 3), int(yp)), img)
                    cx += cw
                cx += od.textlength(" ", font=fl)

            if next_text:
                bbox_n = od.textbbox((0, 0), next_text, font=get_font(NEXT_FONT_SIZE))
                nw = bbox_n[2] - bbox_n[0]
                nx = W // 2 - nw // 2
                ny = H - 85
                for dx, dy in SHADOW:
                    od.text((nx + dx, ny + dy), next_text, font=get_font(NEXT_FONT_SIZE),
                            fill=(0, 0, 0, 200))
                od.text((nx, ny), next_text, font=get_font(NEXT_FONT_SIZE),
                        fill=NEXT + (255,))

        # Narrative intertitles
        render_intertitle(t, od, fonts)

        # Dedication at end
        if dedication and t > DURATION - 7.0:
            a = min(1.0, (t - (DURATION - 7.0)) / 1.2)
            bbox_d = od.textbbox((0, 0), dedication, font=get_font(DEDICATION_FONT_SIZE))
            dw = bbox_d[2] - bbox_d[0]
            dx = W // 2 - dw // 2
            dy = H // 2 + 80
            for sx, sy in SHADOW:
                od.text((dx + sx, dy + sy), dedication, font=get_font(DEDICATION_FONT_SIZE),
                        fill=(0, 0, 0, int(200 * a)))
            od.text((dx, dy), dedication, font=get_font(DEDICATION_FONT_SIZE),
                    fill=(255, 235, 205, int(255 * a)))

        # Compose
        frame = Image.alpha_composite(bg_frame, ov)

        # Letterbox
        frame = draw_letterbox(frame)

        # Fade in/out
        fade_in = 1.5
        fade_out = 3.0
        fade = 0.0
        if t < fade_in:
            fade = 1.0 - t / fade_in
        elif t > DURATION - fade_out:
            fade = (t - (DURATION - fade_out)) / fade_out
        if fade > 0:
            black = Image.new("RGBA", (W, H), (0, 0, 0, int(max(0.0, min(1.0, fade)) * 255)))
            frame = Image.alpha_composite(frame, black)

        frame_rgb = frame.convert("RGB")
        frame_np = np.array(frame_rgb)
        frame_np = add_film_grain(frame_np, 0.015)
        video.write(cv2.cvtColor(frame_np, cv2.COLOR_RGB2BGR))

        if fi - lr >= FPS * 15 or fi == TOTAL_FRAMES - 1:
            print(f"  {fi + 1}/{TOTAL_FRAMES} ({(fi + 1) / TOTAL_FRAMES * 100:.0f}%)")
            lr = fi

    video.release()

    audio_path = ROOT / "Tonight We Run.wav"
    print("Adding audio...")
    if audio_path.exists():
        subprocess.run(
            ["ffmpeg", "-y", "-i", str(VIDEO_ONLY), "-i", str(audio_path),
             "-c:v", "libx264", "-c:a", "aac", "-pix_fmt", "yuv420p",
             "-shortest", "-movflags", "+faststart", str(FINAL)],
            check=True,
        )
    else:
        subprocess.run(
            ["ffmpeg", "-y", "-i", str(VIDEO_ONLY),
             "-c:v", "libx264", "-pix_fmt", "yuv420p",
             "-movflags", "+faststart", str(FINAL)],
            check=True,
        )
    size_mb = Path(FINAL).stat().st_size / 1024 / 1024
    print(f"DONE: {FINAL} ({size_mb:.1f} MB)")


if __name__ == "__main__":
    main()
