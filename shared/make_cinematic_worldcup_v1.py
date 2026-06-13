#!/usr/bin/env python3
from __future__ import annotations

import json, math, subprocess
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageEnhance, ImageFilter, ImageFont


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

VIDEO_ONLY = OUT_DIR / "tonight_we_run_worldcup_v1_video_only.mp4"
FINAL = ROOT / "tonight_we_run_worldcup_v1_cinematic.mp4"
CONTACT = OUT_DIR / "worldcup_v1_contact_sheet.jpg"

FONT_REG = "/System/Library/Fonts/Supplemental/Arial.ttf"
FONT_BOLD = "/System/Library/Fonts/Supplemental/Arial Bold.ttf"

FONT_SIZE = 64
FONT_SIZE_CHORUS = 76
NEXT_FONT_SIZE = 44
SUNG = (255, 212, 56)
UNSUNG = (255, 255, 255)
NEXT = (235, 235, 235)
SHADOW = [(-2, -2), (-2, 2), (2, -2), (2, 2)]

TITLE_FONT_SIZE = 108
DEDICATION_FONT_SIZE = 58

CHORUS_KEYS = ("chorus", "điệp khúc", "diep khuc", "hook", "refrain")

SCENES = [
    (0.0,    5.5,    "01_empty_stadium_dusk.png"),
    (5.5,    13.0,   "02_player_tunnel_walk.png"),
    (13.0,   22.0,   "03_boots_football_grass.png"),
    (22.0,   30.5,   "04_crowd_flags_anthem.png"),
    (30.5,   38.0,   "05_city_lights_stadium.png"),
    (38.0,   44.0,   "06_fans_excited_young.png"),
    (44.0,   50.5,   "07_players_huddle_preparation.png"),
    (50.5,   57.5,   "08_team_huddle_motivation.png"),
    (57.5,   64.5,   "09_fans_scarves_raised.png"),
    (64.5,   72.5,   "10_players_sprinting.png"),
    (72.5,   80.0,   "11_goal_celebration.png"),
    (80.0,   89.0,   "12_crowd_cheering_wave.png"),
    (89.0,   96.5,   "13_player_fist_pump.png"),
    (96.5,   99.5,   "14_moment_of_silence.png"),
    (99.5,   108.0,  "15_diverse_fans_singing.png"),
    (108.0,  118.0,  "16_kids_street_football.png"),
    (118.0,  126.5,  "17_player_determination.png"),
    (126.5,  133.0,  "18_flags_waving_national.png"),
    (133.0,  138.0,  "19_night_stadium_glow.png"),
    (138.0,  147.0,  "20_action_pitch_dribble.png"),
    (147.0,  153.5,  "21_victory_embrace.png"),
    (153.5,  162.0,  "22_slow_motion_emotion.png"),
    (162.0,  170.0,  "23_everybody_jump_stadium.png"),
    (170.0,  178.5,  "24_fans_arms_up.png"),
    (178.5,  183.5,  "25_breather_midfield.png"),
    (183.5,  191.0,  "26_trophy_held_high.png"),
    (191.0,  199.0,  "27_confetti_victory.png"),
    (199.0,  210.0,  "28_team_trophy_celebration.png"),
    (210.0,  222.0,  "29_sunset_stadium_glory.png"),
    (222.0,  DURATION, "30_night_fireworks_stadium.png"),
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
    for _start, _end, name in SCENES:
        if name in stills:
            continue
        p = ASSETS / name
        if not p.exists():
            print(f"  [WARN] missing: {name}, using placeholder")
            placeholder = Image.new("RGB", (2304, 1296), (20, 30, 50))
            stills[name] = placeholder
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


def scene_at(t: float, sc: list) -> tuple[int, int, str]:
    for idx, (s, e, name) in enumerate(sc):
        if s <= t < e:
            return idx, len(sc), name
    return len(sc) - 1, len(sc), sc[-1][2]


def compute_crossfade(t: float, stills: dict[str, Image.Image], sc: list) -> Image.Image:
    idx, total, cur_name = scene_at(t, sc)
    cur = stills[cur_name]
    if idx == 0 or idx >= total - 1:
        return cur
    fade_window = min(1.5, (sc[idx][0] - sc[idx - 1][1]) * 0.5)
    if t < sc[idx][0] + fade_window and t > sc[idx - 1][1]:
        alpha = (t - sc[idx - 1][1]) / fade_window if fade_window > 0 else 1.0
        alpha = max(0.0, min(1.0, alpha))
        prev = stills[sc[idx - 1][2]]
        return Image.blend(prev, cur, alpha)
    return cur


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
    f_ded = get_font(DEDICATION_FONT_SIZE)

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

        bg_frame = compute_crossfade(t, stills, SCENES)
        bg_frame = bg_frame.resize((W, H), Image.LANCZOS)
        bg_frame = bg_frame.convert("RGBA")
        ov = Image.new("RGBA", (W, H), (0, 0, 0, 0))
        od = ImageDraw.Draw(ov)

        for i in range(560, H):
            a = int(190 * (1 - (H - i) / (H - 560)))
            od.rectangle([(0, i), (W, i + 1)], fill=(0, 0, 0, max(0, min(a, 190))))

        li = -1
        for idx, (ws, we, _entries, _emph, _nxt) in enumerate(wins):
            if ws <= t < we:
                li = idx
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
                ty = H // 2 - 60
                for dx, dy in SHADOW:
                    od.text((tx + dx, ty + dy), title, font=f_title, fill=(0, 0, 0, int(200 * a)))
                od.text((tx, ty), title, font=f_title, fill=(255, 220, 180, int(255 * a)))

                sub = "World Cup 2026"
                sf = get_font(48)
                bbox2 = od.textbbox((0, 0), sub, font=sf)
                sw = bbox2[2] - bbox2[0]
                sx = W // 2 - sw // 2
                sy = H // 2 + 30
                for dx, dy in SHADOW:
                    od.text((sx + dx, sy + dy), sub, font=sf, fill=(0, 0, 0, int(160 * a)))
                od.text((sx, sy), sub, font=sf, fill=(255, 200, 100, int(200 * a)))

        if li >= 0:
            ws, we, entries, emph, next_text = wins[li]
            fl = get_font(FONT_SIZE_CHORUS if emph else FONT_SIZE)
            m_a, m_d = fl.getmetrics()
            ch_h = m_a + m_d + 20

            line_text = " ".join(e[0] for e in entries)
            bbox = od.textbbox((0, 0), line_text, font=fl)
            line_w = bbox[2] - bbox[0]
            lx = W // 2 - line_w // 2
            yp = H - 235

            if emph:
                halo = Image.new("RGBA", (W, H), (0, 0, 0, 0))
                hd = ImageDraw.Draw(halo)
                hd.text((lx + 3, yp - 5), line_text, font=fl, fill=(255, 200, 90, 255))
                halo = halo.filter(ImageFilter.GaussianBlur(9))
                halo.putalpha(halo.split()[3].point(lambda v: int(v * 0.5)))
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
                        sx = int(cwi * prog)
                        sweep = Image.new("L", (cwi, ch_h), 0)
                        if sx > 0:
                            ImageDraw.Draw(sweep).rectangle([(0, 0), (sx, ch_h)], fill=255)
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
                ny = H - 95
                for dx, dy in SHADOW:
                    od.text((nx + dx, ny + dy), next_text, font=get_font(NEXT_FONT_SIZE),
                            fill=(0, 0, 0, 200))
                od.text((nx, ny), next_text, font=get_font(NEXT_FONT_SIZE),
                        fill=NEXT + (255,))

        if dedication and t > DURATION - 7.0:
            a = min(1.0, (t - (DURATION - 7.0)) / 1.2)
            bbox_d = od.textbbox((0, 0), dedication, font=f_ded)
            dw = bbox_d[2] - bbox_d[0]
            dx = W // 2 - dw // 2
            dy = H // 2 + 60
            for sx, sy in SHADOW:
                od.text((dx + sx, dy + sy), dedication, font=f_ded, fill=(0, 0, 0, int(200 * a)))
            od.text((dx, dy), dedication, font=f_ded, fill=(255, 235, 205, int(255 * a)))

        frame = Image.alpha_composite(bg_frame, ov)

        fade_in = 1.2
        fade_out = 2.8
        fade = 0.0
        if t < fade_in:
            fade = 1.0 - t / fade_in
        elif t > DURATION - fade_out:
            fade = (t - (DURATION - fade_out)) / fade_out
        if fade > 0:
            black = Image.new("RGBA", (W, H), (0, 0, 0, int(max(0.0, min(1.0, fade)) * 255)))
            frame = Image.alpha_composite(frame, black)

        frame = frame.convert("RGB")
        video.write(cv2.cvtColor(np.array(frame), cv2.COLOR_RGB2BGR))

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

    check_dir = OUT_DIR / "check_frames"
    check_dir.mkdir(exist_ok=True)
    sample_times = [4, 10, 20, 34, 48, 60, 75, 88, 105, 120, 140, 155, 170, 190, 210, 225]
    for st in sample_times:
        subprocess.run(
            ["ffmpeg", "-y", "-ss", str(st), "-i", str(FINAL),
             "-frames:v", "1", str(check_dir / f"check_{st}s.png"),
             "-loglevel", "error"],
        )
    thumbs = []
    for p in sorted(check_dir.glob("check_*.png")):
        im = Image.open(p).convert("RGB")
        im.thumbnail((480, 270), Image.Resampling.LANCZOS)
        c = Image.new("RGB", (480, 270), (0, 0, 0))
        c.paste(im, ((480 - im.width) // 2, (270 - im.height) // 2))
        thumbs.append((p.stem, c))
    cols = 4
    rows = (len(thumbs) + cols - 1) // cols
    sheet = Image.new("RGB", (480 * cols, 270 * rows), (0, 0, 0))
    sd = ImageDraw.Draw(sheet)
    for i, (name, im) in enumerate(thumbs):
        x = (i % cols) * 480
        y = (i // cols) * 270
        sheet.paste(im, (x, y))
        sd.rectangle((x, y, x + 110, y + 26), fill=(0, 0, 0))
        sd.text((x + 8, y + 7), name, fill=(255, 255, 255))
    sheet.save(CONTACT, quality=92)
    print(f"Contact sheet: {CONTACT}")


if __name__ == "__main__":
    main()
