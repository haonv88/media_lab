#!/usr/bin/env python3
"""
Baby Dance Generator - Wan 2.1 I2V (ComfyUI native)

Sinh video em bé nhảy theo nhạc bằng Wan 2.1 I2V + ComfyUI.
Có 2 cách: prompt-only (Cách 1) hoặc skeleton control (Cách 2).

Usage:
  python3 make_baby_dance_wan.py                          # Full quality
  WAN_LOW_MEM=1 python3 make_baby_dance_wan.py            # Low memory (MPS)
  WAN_LOW_MEM=1 python3 make_baby_dance_wan.py --resume   # Resume
  nohup ... > baby_dance.log 2>&1 &                       # No shell timeout
"""

import json, os, sys, time, uuid, subprocess, atexit, shutil, re, math
from pathlib import Path
from urllib import request as urllib_request
from urllib.error import HTTPError, URLError
import numpy as np
import cv2

# ── CẤU HÌNH ──

COMFYUI_DIR = Path("/Users/hao/projects/ComfyUI")
VENV_PYTHON = COMFYUI_DIR / "venv" / "bin" / "python"
MAIN_PY = COMFYUI_DIR / "main.py"
SERVER_ADDR = "127.0.0.1:8188"
OUTPUT_DIR = COMFYUI_DIR / "output"
INPUT_DIR = COMFYUI_DIR / "input"
CHECKPOINT_FILE = OUTPUT_DIR / "generation_progress.json"

USE_GGUF = True
USE_CACH2 = True

if USE_GGUF:
    WAN_I2V_MODEL = "wan2.1-fun-14b-control-Q6_K.gguf" if USE_CACH2 else "wan2.1-i2v-14b-720p-Q6_K.gguf"
    UNET_LOADER_NODE = "UnetLoaderGGUF"
    UNET_LOADER_PARAMS = {"unet_name": WAN_I2V_MODEL}
else:
    SUFFIX = "wan2.1_i2v_720p_14B_fp8_e4m3fn_scaled.safetensors"
    WAN_I2V_MODEL = SUFFIX.replace("i2v", "fun_control") if USE_CACH2 else SUFFIX
    UNET_LOADER_NODE = "UNETLoader"
    UNET_LOADER_PARAMS = {"unet_name": WAN_I2V_MODEL, "weight_dtype": "default"}

WAN_VAE = "wan_2.1_vae.safetensors"
WAN_TE = "umt5_xxl_fp8_e4m3fn_scaled.safetensors"
CLIP_VISION = "clip_vision_h.safetensors"

W, H = 720, 720
CLIP_DURATION = 4
FPS = 24
STEPS = 30
CFG = 5.0
SHIFT = 8.0

if os.environ.get("WAN_LOW_MEM") == "1":
    W, H = 384, 384
    CLIP_DURATION = 2
    FPS = 12
    STEPS = 5

FRAMES_PER_CLIP = CLIP_DURATION * FPS

SOURCE_IMAGE = Path("/Users/hao/projects/media_lab/videos/sample_image/baby.png")
SOURCE_AUDIO = Path("/Users/hao/projects/media_lab/videos/sample_audio/Bimba Lolo Bong.wav")
OUT_VIDEO = Path(__file__).resolve().parent / "baby_dancing_wan.mp4"

DANCE_PROMPTS = [
    "A cute 4-year-old preschool boy dancing happily in place, "
    "waving right hand gently, smiling joyfully, "
    "full body visible, both arms clearly visible, "
    "arms extended away from body, hands clearly visible, open palms, "
    "realistic hands with five fingers, smooth arm movement, "
    "natural human anatomy, accurate body proportions, cute smile, "
    "stable character consistency, no motion blur, "
    "static camera, cinematic lighting, soft daylight, "
    "photorealistic, best quality",
    "A cute preschool boy 4 years old dancing on stage, "
    "swaying body left and right gently, "
    "full body visible, both arms clearly visible, "
    "arms extended away from body, hands clearly visible, open palms, "
    "realistic hands with five fingers, smooth movement, "
    "natural human anatomy, accurate body proportions, cute smile, "
    "stable character consistency, no motion blur, "
    "static camera, cinematic lighting, soft daylight, "
    "photorealistic, best quality",
    "A cute 4-year-old child dancing on stage, "
    "taking tiny steps left and right, waving hands, "
    "full body visible, both arms clearly visible, "
    "arms extended away from body, both hands visible at all times, "
    "realistic hands with five fingers, smooth arm movement, "
    "natural human anatomy, accurate body proportions, cute smile, "
    "stable character consistency, no motion blur, "
    "static camera, cinematic lighting, soft daylight, "
    "photorealistic, best quality",
    "A cute preschool boy 4 years old bouncing gently on stage, "
    "small up and down movement, smiling joyfully, "
    "full body visible, both arms clearly visible, "
    "arms extended away from body, hands clearly visible, "
    "realistic hands with five fingers, smooth movement, "
    "natural human anatomy, accurate body proportions, cute smile, "
    "stable character consistency, no motion blur, "
    "static camera, cinematic lighting, soft daylight, "
    "photorealistic, best quality",
    "A cute 4-year-old boy on a brightly lit stage, "
    "swinging arms gently side to side, smiling, "
    "full body visible, both arms clearly visible, "
    "arms extended away from body, both hands visible at all times, "
    "realistic hands with five fingers, smooth arm movement, "
    "natural human anatomy, accurate body proportions, cute smile, "
    "stable character consistency, no motion blur, "
    "static camera, cinematic lighting, soft daylight, "
    "photorealistic, best quality",
    "A cute preschool boy 4 years old on a stage, "
    "turning body slightly left and right, waving one hand, "
    "full body visible, both arms clearly visible, "
    "arms extended away from body, hands clearly visible, open palms, "
    "realistic hands with five fingers, smooth movement, "
    "natural human anatomy, accurate body proportions, cute smile, "
    "stable character consistency, no motion blur, "
    "static camera, cinematic lighting, soft daylight, "
    "photorealistic, best quality",
]

NEGATIVE_PROMPT = (
    "missing hand, extra hand, extra fingers, fused fingers, "
    "deformed fingers, mutated hand, cropped arms, "
    "broken arm, disconnected limb, missing limb, "
    "floating hand, duplicate arm, extra arm, "
    "bad anatomy, twisted body, warped body, deformed body, "
    "low quality, blurry, motion artifacts, "
    "frame inconsistency, character changing, identity drift, "
    "distorted face, ugly, disfigured, "
    "energetic dance, breakdance, fast dance, "
    "camera spinning, camera orbit, "
    "worst quality, low quality"
)

# ── SKELETON GENERATOR ──

SKELETON_BONES = [
    (0,1),(0,2),(1,3),(2,4),(5,6),
    (5,7),(7,9),(6,8),(8,10),
    (11,12),(5,11),(6,12),
    (11,13),(13,15),(12,14),(14,16),
]

COLOR_WHITE = (240, 240, 240)
COLOR_LARM = (200, 180, 0)
COLOR_RARM = (0, 120, 240)
COLOR_HAND = (0, 220, 255)

BONES_LEFT_ARM = [(5,7),(7,9)]
BONES_RIGHT_ARM = [(6,8),(8,10)]
BONES_LEGS = [(11,13),(13,15),(12,14),(14,16)]
BONES_TORSO = [(5,6),(5,11),(6,12),(11,12)]
BONES_HEAD = [(0,1),(0,2),(1,3),(2,4)]

def _skel(cx, cy, sc, tilt, l_arm, r_arm, l_leg, r_leg, bounce, step, sway_h):
    cy += bounce
    al = 0.28 * H * sc
    ll_ = 0.25 * H * sc
    sw = 0.18 * W * sc
    hw = 0.14 * W * sc
    t_sh = tilt * 0.06 * W * sc
    t_hp = tilt * 0.04 * W * sc
    shx = sway_h * 0.03 * W * sc
    ls = (cx - sw + t_sh + shx, cy - 0.24 * H * sc)
    rs = (cx + sw - t_sh + shx, cy - 0.24 * H * sc)
    lh = (cx - hw + t_hp + shx * 0.5, cy + 0.02)
    rh = (cx + hw - t_hp + shx * 0.5, cy + 0.02)
    nx, ny = cx + shx, cy - 0.28 * H * sc
    hr = 0.035 * H * sc
    le = (nx - hr * 0.4, ny - hr * 0.2)
    re = (nx + hr * 0.4, ny - hr * 0.2)
    l_ear = (nx - hr * 0.9, ny + hr * 0.1)
    r_ear = (nx + hr * 0.9, ny + hr * 0.1)
    lelb = (ls[0] + math.sin(l_arm) * al * 0.65, ls[1] + math.cos(l_arm) * al * 0.65)
    lwri = (lelb[0] + math.sin(l_arm * 0.6) * al * 0.35, lelb[1] + math.cos(l_arm * 0.6) * al * 0.35)
    relb = (rs[0] + math.sin(r_arm) * al * 0.65, rs[1] + math.cos(r_arm) * al * 0.65)
    rwri = (relb[0] + math.sin(r_arm * 0.6) * al * 0.35, relb[1] + math.cos(r_arm * 0.6) * al * 0.35)
    so = step * W * sc * 0.12
    lk = (lh[0] - so + math.sin(l_leg) * ll_ * 0.4, lh[1] + math.cos(l_leg) * ll_)
    la = (lk[0] + math.sin(l_leg * 0.4) * ll_ * 0.35, lk[1] + math.cos(l_leg * 0.4) * ll_)
    rk = (rh[0] + so + math.sin(r_leg) * ll_ * 0.4, rh[1] + math.cos(r_leg) * ll_)
    ra = (rk[0] + math.sin(r_leg * 0.4) * ll_ * 0.35, rk[1] + math.cos(r_leg * 0.4) * ll_)
    pts = [(nx,ny),le,re,l_ear,r_ear,ls,rs,lelb,relb,lwri,rwri,lh,rh,lk,rk,la,ra]
    return np.array(pts, dtype=np.float32)

def _render(pts):
    canvas = np.zeros((H, W, 3), dtype=np.uint8)
    for a, b in BONES_LEGS:
        cv2.line(canvas, (int(pts[a][0]), int(pts[a][1])),
                 (int(pts[b][0]), int(pts[b][1])), (120, 120, 120), 3)
    for a, b in BONES_TORSO:
        cv2.line(canvas, (int(pts[a][0]), int(pts[a][1])),
                 (int(pts[b][0]), int(pts[b][1])), COLOR_WHITE, 4)
    for a, b in BONES_LEFT_ARM:
        cv2.line(canvas, (int(pts[a][0]), int(pts[a][1])),
                 (int(pts[b][0]), int(pts[b][1])), COLOR_LARM, 5)
    for a, b in BONES_RIGHT_ARM:
        cv2.line(canvas, (int(pts[a][0]), int(pts[a][1])),
                 (int(pts[b][0]), int(pts[b][1])), COLOR_RARM, 5)
    for a, b in BONES_HEAD:
        cv2.line(canvas, (int(pts[a][0]), int(pts[a][1])),
                 (int(pts[b][0]), int(pts[b][1])), COLOR_WHITE, 3)
    for i, p in enumerate(pts):
        x, y = int(p[0]), int(p[1])
        if i in (9, 10):
            cv2.circle(canvas, (x, y), 14, COLOR_HAND, -1)
            cv2.circle(canvas, (x, y), 18, COLOR_HAND, 2)
        elif i in (7, 8):
            cv2.circle(canvas, (x, y), 8, (200, 200, 200), -1)
        elif i in (5, 6):
            cv2.circle(canvas, (x, y), 7, COLOR_WHITE, -1)
        elif i in (13, 14, 15, 16):
            cv2.circle(canvas, (x, y), 6, (150, 150, 150), -1)
        else:
            cv2.circle(canvas, (x, y), 5, COLOR_WHITE, -1)
    for i in (9, 10):
        x, y = int(pts[i][0]), int(pts[i][1])
        for dx, dy in [(-8, -5), (8, -5), (0, 8)]:
            cv2.circle(canvas, (x+dx, y+dy), 5, COLOR_HAND, -1)
    return canvas

DANCE_TYPES = ["wave_right", "sway", "step_lr", "bounce", "arms_swing", "turn"]

def make_skeleton_clip(output_file, num_frames, dance_type):
    cx, cy = W // 2, int(H * 0.55)
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    writer = cv2.VideoWriter(str(output_file), fourcc, FPS, (W, H))
    for fi in range(num_frames):
        t = fi / max(num_frames, 1)
        theta = t * 2 * math.pi
        tilt = l_arm = r_arm = l_leg = r_leg = bounce = step = sway_h = 0
        if dance_type == "wave_right":
            r_arm = 0.4 + math.sin(theta * 2) * 0.9
            l_arm = -0.5 + math.sin(theta * 2 + 1.5) * 0.3
            bounce = math.sin(theta * 4) * 2
            sway_h = math.sin(theta * 2) * 0.3
        elif dance_type == "sway":
            tilt = math.sin(theta) * 0.4
            l_arm = -0.3 + math.sin(theta) * 0.6
            r_arm = 0.3 - math.sin(theta) * 0.6
            bounce = math.sin(theta * 2) * 2
            sway_h = math.sin(theta) * 0.6
        elif dance_type == "step_lr":
            step = math.sin(theta) * 0.7
            l_arm = -0.8 + abs(math.sin(theta)) * 0.8
            r_arm = 0.8 - abs(math.sin(theta)) * 0.8
            l_leg = -step * 0.25; r_leg = step * 0.25
            bounce = abs(math.sin(theta)) * 3
            sway_h = math.sin(theta) * 0.5
        elif dance_type == "bounce":
            bounce = abs(math.sin(theta * 2)) * 6
            lift = math.sin(theta * 2) * 0.5
            l_arm = -0.8 - lift
            r_arm = 0.8 + lift
            l_leg = -math.sin(theta * 4) * 0.08
            r_leg = math.sin(theta * 4) * 0.08
            sway_h = math.sin(theta) * 0.2
        elif dance_type == "arms_swing":
            l_arm = -0.5 + math.sin(theta) * 1.2
            r_arm = 0.5 + math.sin(theta + math.pi) * 1.2
            bounce = math.sin(theta * 2) * 2
            tilt = math.sin(theta) * 0.15
        elif dance_type == "turn":
            tilt = math.sin(theta) * 0.35
            step = math.sin(theta) * 0.2
            l_arm = -1.0 + math.sin(theta * 1.5) * 0.5
            r_arm = 1.0 - math.sin(theta * 1.5) * 0.5
            bounce = abs(math.sin(theta * 2)) * 2
            sway_h = math.sin(theta) * 0.4
        pts = _skel(cx, cy, 0.9, tilt, l_arm, r_arm, l_leg, r_leg, bounce, step, sway_h)
        writer.write(_render(pts))
    writer.release()

# ── COMFYUI API ──

comfy_process = None
CLIENT_ID = str(uuid.uuid4())

def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)

def start_comfy():
    global comfy_process
    cmd = [str(VENV_PYTHON), str(MAIN_PY), "--listen",
           "--use-pytorch-cross-attention", "--fp16-unet"]
    comfy_process = subprocess.Popen(
        cmd, cwd=str(COMFYUI_DIR),
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )
    log("Starting ComfyUI...")
    for i in range(120):
        time.sleep(1)
        try:
            urllib_request.urlopen(f"http://{SERVER_ADDR}/system_stats", timeout=2)
            log("ComfyUI ready")
            return
        except Exception:
            if i % 20 == 19:
                log(f"  waiting {i+1}s...")
    raise RuntimeError("ComfyUI didn't start in 120s")

def stop_comfy():
    global comfy_process
    if comfy_process:
        comfy_process.terminate()
        try:
            comfy_process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            comfy_process.kill()
        comfy_process = None

def comfy_healthy():
    try:
        urllib_request.urlopen(f"http://{SERVER_ADDR}/system_stats", timeout=3)
        return True
    except Exception:
        return False

def queue_prompt(workflow, timeout=120):
    prompt_id = str(uuid.uuid4())
    p = {"prompt": workflow, "client_id": CLIENT_ID, "prompt_id": prompt_id}
    data = json.dumps(p).encode("utf-8")
    req = urllib_request.Request(f"http://{SERVER_ADDR}/prompt", data=data)
    try:
        resp = json.loads(urllib_request.urlopen(req, timeout=timeout).read())
    except HTTPError as e:
        body = e.read().decode()[:500]
        raise RuntimeError(f"HTTP {e.code}: {body}")
    return prompt_id

def wait_for_prompt(prompt_id, timeout, min_outputs):
    deadline = time.time() + timeout
    last_health = time.time()
    last_log = time.time()
    while time.time() < deadline:
        now = time.time()
        if now - last_health > 30:
            if not comfy_healthy():
                raise RuntimeError("ComfyUI server died")
            last_health = now
        if now - last_log > 60:
            elapsed = int(now - (deadline - timeout))
            log(f"  Still waiting... {elapsed}s elapsed (timeout {timeout}s)")
            last_log = now
        try:
            req = urllib_request.urlopen(
                f"http://{SERVER_ADDR}/history/{prompt_id}", timeout=5)
            history = json.loads(req.read())
        except (URLError, json.JSONDecodeError):
            history = {}
        if prompt_id in history:
            status = history[prompt_id].get("status", {})
            if status.get("completed"):
                msg = status.get("error", None)
                if msg:
                    raise RuntimeError(f"Execution error: {msg}")
                outputs = sorted(OUTPUT_DIR.glob("baby_dance_clip_*.png"),
                                 key=lambda f: f.stat().st_mtime)
                got = len(outputs)
                need = max(int(min_outputs * 0.7), min_outputs - 4)
                if got >= need:
                    return outputs
                raise RuntimeError(
                    f"Completed but only {got}/{min_outputs} files (need {need})")
            if status.get("error"):
                raise RuntimeError(f"Execution error: {status['error']}")
        time.sleep(2)
    raise TimeoutError(f"Prompt {prompt_id[:8]}... timed out after {timeout}s")

def load_image_to_input(src_path, filename):
    dest = INPUT_DIR / filename
    shutil.copy2(str(src_path), str(dest))
    return filename

# ── WORKFLOW BUILDER ──

class Wk:
    def __init__(self):
        self.wk = {}
        self.nid = 1
    def add(self, class_type, inputs, title=None):
        _id = str(self.nid)
        self.nid += 1
        self.wk[_id] = {"class_type": class_type, "inputs": inputs}
        if title:
            self.wk[_id]["_meta"] = {"title": title}
        return _id
    def build(self):
        return self.wk

def build_i2v_workflow(seed, prompt, neg, input_image, length):
    g = Wk()
    id_unet = g.add(UNET_LOADER_NODE, UNET_LOADER_PARAMS)
    id_clip = g.add("CLIPLoader", {"clip_name": WAN_TE, "type": "wan"})
    id_vae = g.add("VAELoader", {"vae_name": WAN_VAE})
    id_cv = g.add("CLIPVisionLoader", {"clip_name": CLIP_VISION})
    id_img = g.add("LoadImage", {"image": input_image})
    id_cv_enc = g.add("CLIPVisionEncode", {
        "clip_vision": [id_cv, 0], "image": [id_img, 0], "crop": "none"})
    id_pos = g.add("CLIPTextEncode", {"clip": [id_clip, 0], "text": prompt})
    id_neg = g.add("CLIPTextEncode", {"clip": [id_clip, 0], "text": neg})
    id_wan = g.add("WanImageToVideo", {
        "positive": [id_pos, 0], "negative": [id_neg, 0],
        "vae": [id_vae, 0], "width": W, "height": H,
        "length": length, "batch_size": 1,
        "clip_vision_output": [id_cv_enc, 0], "start_image": [id_img, 0]})
    id_sh = g.add("ModelSamplingSD3", {"model": [id_unet, 0], "shift": SHIFT})
    id_sa = g.add("KSampler", {
        "seed": seed, "steps": STEPS, "cfg": CFG,
        "sampler_name": "euler", "scheduler": "simple", "denoise": 1.0,
        "model": [id_sh, 0], "positive": [id_wan, 0],
        "negative": [id_wan, 1], "latent_image": [id_wan, 2]})
    id_dec = g.add("VAEDecode", {"samples": [id_sa, 0], "vae": [id_vae, 0]})
    g.add("SaveImage", {"filename_prefix": "baby_dance_clip", "images": [id_dec, 0]})
    return g.build()

def build_funcontrol_workflow(seed, prompt, neg, input_image, skeleton_video, length):
    g = Wk()
    id_unet = g.add(UNET_LOADER_NODE, UNET_LOADER_PARAMS)
    id_clip = g.add("CLIPLoader", {"clip_name": WAN_TE, "type": "wan"})
    id_vae = g.add("VAELoader", {"vae_name": WAN_VAE})
    id_cv = g.add("CLIPVisionLoader", {"clip_name": CLIP_VISION})
    id_img = g.add("LoadImage", {"image": input_image})
    id_skel = g.add("LoadVideo", {"file": skeleton_video})
    id_skel_frames = g.add("GetVideoComponents", {"video": [id_skel, 0]})
    id_cv_enc = g.add("CLIPVisionEncode", {
        "clip_vision": [id_cv, 0], "image": [id_img, 0], "crop": "none"})
    id_pos = g.add("CLIPTextEncode", {"clip": [id_clip, 0], "text": prompt})
    id_neg = g.add("CLIPTextEncode", {"clip": [id_clip, 0], "text": neg})
    id_wan = g.add("WanFunControlToVideo", {
        "positive": [id_pos, 0], "negative": [id_neg, 0],
        "vae": [id_vae, 0], "width": W, "height": H,
        "length": length, "batch_size": 1,
        "clip_vision_output": [id_cv_enc, 0],
        "start_image": [id_img, 0],
        "control_video": [id_skel_frames, 0]})
    id_sh = g.add("ModelSamplingSD3", {"model": [id_unet, 0], "shift": SHIFT})
    id_sa = g.add("KSampler", {
        "seed": seed, "steps": STEPS, "cfg": CFG,
        "sampler_name": "euler", "scheduler": "simple", "denoise": 1.0,
        "model": [id_sh, 0], "positive": [id_wan, 0],
        "negative": [id_wan, 1], "latent_image": [id_wan, 2]})
    id_dec = g.add("VAEDecode", {"samples": [id_sa, 0], "vae": [id_vae, 0]})
    g.add("SaveImage", {"filename_prefix": "baby_dance_clip", "images": [id_dec, 0]})
    return g.build()

# ── STITCHING ──

def stitch_clips(clip_dirs, audio_path, output_path, fps=FPS, res=(W, H)):
    temp_dir = Path(output_path).parent / "_temp_stitch"
    if temp_dir.exists():
        shutil.rmtree(temp_dir)
    temp_dir.mkdir(parents=True)
    clip_videos = []
    for i, folder in enumerate(clip_dirs):
        out = temp_dir / f"clip_{i:04d}.mp4"
        frames = sorted(folder.glob("*.png"),
                        key=lambda x: int(re.search(r'(\d+)', x.stem).group(1)))
        if not frames:
            continue
        pattern = str(folder / "frame_%05d.png")
        r = subprocess.run([
            "ffmpeg", "-y", "-framerate", str(fps), "-start_number", "0",
            "-i", pattern, "-pix_fmt", "yuv420p", "-c:v", "libx264",
            "-r", str(fps), "-vf", f"scale={res[0]}:{res[1]},setsar=1",
            str(out),
        ], capture_output=True, text=True)
        if r.returncode != 0:
            log(f"  ffmpeg error clip {i}: {r.stderr[:200]}")
            continue
        clip_videos.append(out)
    if not clip_videos:
        log("No clips to stitch")
        return
    concat = temp_dir / "concat.txt"
    with open(concat, "w") as f:
        for c in clip_videos:
            f.write(f"file '{c}'\n")
    merged = temp_dir / "merged.mp4"
    subprocess.run([
        "ffmpeg", "-y", "-f", "concat", "-safe", "0",
        "-i", str(concat), "-c", "copy", str(merged),
    ], check=True, capture_output=True)
    subprocess.run([
        "ffmpeg", "-y",
        "-i", str(merged), "-i", str(audio_path),
        "-c:v", "libx264", "-c:a", "aac",
        "-shortest", "-pix_fmt", "yuv420p", str(output_path),
    ], check=True, capture_output=True)
    shutil.rmtree(temp_dir, ignore_errors=True)
    size = os.path.getsize(output_path) / 1024 / 1024
    log(f"Final video: {output_path} ({size:.1f} MB)")

# ── MAIN ──

def main():
    mode = "Cách 2 (Fun Control + Skeleton)" if USE_CACH2 else "Cách 1 (I2V thuần)"
    log(f"Baby Dance Generator - Wan 2.1 ({mode})")
    log(f"  Model: {WAN_I2V_MODEL}  |  {W}x{H}  |  {STEPS} steps  |  {FPS}fps")

    if not SOURCE_IMAGE.exists() or not SOURCE_AUDIO.exists():
        log("ERROR: missing source files"); sys.exit(1)

    r = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration",
         "-of", "default=noprint_wrappers=1:nokey=1", str(SOURCE_AUDIO)],
        capture_output=True, text=True)
    audio_dur = float(r.stdout.strip())
    num_clips = int(np.ceil(audio_dur / CLIP_DURATION))
    log(f"Audio: {audio_dur:.1f}s -> {num_clips} clips x {CLIP_DURATION}s")

    input_name = load_image_to_input(SOURCE_IMAGE, "baby.png")
    atexit.register(stop_comfy)
    start_comfy()

    resume = "--resume" in sys.argv
    checkpoint = {}
    if resume and CHECKPOINT_FILE.exists():
        checkpoint = json.loads(CHECKPOINT_FILE.read_text())
        log(f"Resuming from checkpoint: {len(checkpoint.get('done', []))} clips done")

    skeleton_videos = []
    if USE_CACH2:
        skel_dir = OUTPUT_DIR / "skeletons"
        skel_dir.mkdir(parents=True, exist_ok=True)
        log("Generating skeleton control videos...")
        for idx in range(num_clips):
            dt = DANCE_TYPES[idx % len(DANCE_TYPES)]
            remaining = audio_dur - idx * CLIP_DURATION
            this_len = min(FRAMES_PER_CLIP, max(8, int(remaining * FPS)))
            skel_file = skel_dir / f"skeleton_{idx:04d}.mp4"
            log(f"  Skeleton {idx+1}/{num_clips}: {dt} ({this_len}fr)")
            make_skeleton_clip(skel_file, this_len, dt)
            input_skel = f"skeleton_{idx:04d}.mp4"
            shutil.copy2(str(skel_file), str(INPUT_DIR / input_skel))
            skeleton_videos.append(f"skeleton_{idx:04d}.mp4")

    done = set(checkpoint.get("done", []))
    clip_folders = []

    for idx in range(num_clips):
        if resume and idx in done:
            folder = OUTPUT_DIR / f"clip_{idx:04d}"
            clip_folders.append(folder)
            log(f"[{idx+1}/{num_clips}] Skip (done)")
            continue

        seed = checkpoint.get("seeds", {}).get(
            str(idx), int(time.time() * 1000 + idx) % (2**31))
        prompt = DANCE_PROMPTS[idx % len(DANCE_PROMPTS)]

        remaining = audio_dur - idx * CLIP_DURATION
        this_len = min(FRAMES_PER_CLIP, max(8, int(remaining * FPS)))
        # Wan GGUF outputs ((L-1)//4)*4+1 frames when requesting L
        # We request enough so actual >= this_len
        k = (this_len + 2) // 4
        wk_len = k * 4 + 1

        for old in OUTPUT_DIR.glob("baby_dance_clip_*.png"):
            old.unlink(missing_ok=True)

        est = max(int(STEPS * wk_len * 0.5) + 300, 600)
        timeout = min(est, 3600)
        last_err = None

        for attempt in range(3):
            label = f"[{idx+1}/{num_clips}] Seed {seed}, {wk_len}fr, {wk_len/FPS:.1f}s"
            if attempt > 0:
                label += f" (try {attempt+1})"
            log(label)

            wk = (build_funcontrol_workflow(seed, prompt, NEGATIVE_PROMPT, input_name,
                                            skeleton_videos[idx], wk_len)
                  if USE_CACH2 else
                  build_i2v_workflow(seed, prompt, NEGATIVE_PROMPT, input_name, wk_len))

            try:
                pid = queue_prompt(wk)
                log(f"  Queued {pid[:8]}... (timeout {timeout}s)")
                clip_frames = wait_for_prompt(pid, timeout, wk_len)
                # Take only what we need (Wan may output more than this_len)
                clip_frames = clip_frames[-this_len:]
                folder = OUTPUT_DIR / f"clip_{idx:04d}"
                folder.mkdir(exist_ok=True)
                for i, fp in enumerate(clip_frames):
                    shutil.move(str(fp), str(folder / f"frame_{i:05d}.png"))
                clip_folders.append(folder)
                for old in OUTPUT_DIR.glob("baby_dance_clip_*.png"):
                    old.unlink(missing_ok=True)
                log(f"  -> {len(clip_frames)} frames")

                done.add(idx)
                checkpoint = {
                    "done": sorted(list(done)),
                    "seeds": {**checkpoint.get("seeds", {}), str(idx): seed},
                }
                CHECKPOINT_FILE.write_text(json.dumps(checkpoint, indent=2))
                break

            except Exception as e:
                last_err = e
                log(f"  ! Attempt {attempt+1} failed: {e}")
                if not comfy_healthy():
                    log("  ComfyUI died, restarting...")
                    stop_comfy()
                    start_comfy()
                time.sleep(5)
        else:
            log(f"  X SKIP clip {idx} (all failed: {last_err})")

    stop_comfy()

    valid = [f for f in clip_folders if f.exists()]
    if not valid:
        log("No clips generated")
        return
    log(f"Stitching {len(valid)} clips with audio...")
    stitch_clips(valid, SOURCE_AUDIO, OUT_VIDEO, fps=FPS, res=(W, H))

if __name__ == "__main__":
    main()
