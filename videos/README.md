# Baby Dance Generator — Wan 2.1 Fun Control

Sinh video em bé nhảy theo nhạc bằng **Wan 2.1 I2V + ComfyUI + skeleton tự sinh**.

## Pipeline

```
Audio (.wav) → chia thành N clips (~2s/clip)
                          │
              Skeleton animation (COCO 17 keypoints)
              Mỗi clip một điệu nhảy khác nhau (luân phiên 6 điệu)
                          │
              Wan Fun Control → I2V từ ảnh gốc + skeleton control
                          │
              Ghép clips + audio → video cuối
```

## Kiến trúc

- **ComfyUI** làm backend rendering engine (REST API)
- **Wan 2.1 Fun Control GGUF** (Q6_K, ~13GB) — model I2V có control
- **OpenCV** — tự sinh skeleton stick figure (không cần DWPose hay video mẫu)
- **ffmpeg** — ghép clips và audio

## Yêu cầu

- ComfyUI >= 0.24.0
- ComfyUI-GGUF custom node
- VideoHelperSuite custom node
- Models (bỏ vào `ComfyUI/models/`):
  - `unet/wan2.1-fun-14b-control-Q6_K.gguf` (Fun Control UNet)
  - `text_encoders/umt5_xxl_fp8_e4m3fn_scaled.safetensors` (UMT5)
  - `vae/wan_2.1_vae.safetensors` (VAE)
  - `clip_vision/clip_vision_h.safetensors` (CLIP Vision)

## Cách chạy

```bash
cd /Users/hao/projects/media_lab/videos

# Full quality — GPU ≥16GB VRAM (ví dụ RTX 5070 Ti)
python3 make_baby_dance_wan.py

# Low memory — Mac MPS/GPU 8-16GB
WAN_LOW_MEM=1 python3 make_baby_dance_wan.py

# Resume từ lần trước
WAN_LOW_MEM=1 python3 make_baby_dance_wan.py --resume

# Chạy nền (tránh shell timeout)
WAN_LOW_MEM=1 nohup python3 make_baby_dance_wan.py --resume > baby_dance.log 2>&1 &
```

## Output

| File | Vị trí |
|------|--------|
| Video cuối | `baby_dancing_wan.mp4` |
| Từng clip | `ComfyUI/output/clip_XXXX/` (file frame_00000.png...) |
| Skeleton | `ComfyUI/output/skeletons/` |
| Checkpoint | `ComfyUI/output/generation_progress.json` |
| Log chạy gần nhất | `baby_dance_run*.log` |

## Thông số

| Param | Full | LOW_MEM |
|-------|------|---------|
| Resolution | 720×720 | 384×384 |
| FPS | 24 | 12 |
| Clip duration | 4s | 2s |
| Steps | 30 | 5 |
| Frames/clip (target) | 96 | 24 |
| Frames/clip (actual) | 97 | 25 (lấy 24) |
| Time/clip | ~30-60s (CUDA) | ~5-7 min (MPS) |

Lưu ý: Wan GGUF output `((L-1)//4)*4+1` frames khi request L. Script tự động compensate.

## Skeleton Design

- 17 keypoints COCO format
- Màu sắc: tay trái = cyan, tay phải = cam, thân = trắng
- Cổ tay (wrist): vòng tròn vàng 18px + 3 chấm phụ
- Cánh tay luôn giữ bên ngoài thân (không đi xuyên silhouette)
- 6 điệu nhảy luân phiên: wave_right, sway, step_lr, bounce, arms_swing, turn

Dùng `cv2.VideoWriter` xuất MP4, cùng FPS & resolution với output.

## Prompt Engineering

**Không dùng "baby"** → Wan hiểu là trẻ sơ sinh, gây lỗi anatomy.
Dùng "preschool boy" / "4 years old child" / "young child".

**Luôn thêm vào positive prompt:**
- `full body visible, both arms clearly visible`
- `arms extended away from body, hands clearly visible, open palms`
- `realistic hands with five fingers, smooth arm movement`
- `stable character consistency, no motion blur`

**Negative prompt phải đầy đủ:**
- `missing hand, extra hand, fused fingers, mutated hand`
- `cropped arms, broken arm, floating hand, duplicate arm`
- `identity drift, character changing, frame inconsistency`

Xem `HUONG_DAN.md` → "Prompt Engineering" cho template đầy đủ.

## Workflow ComfyUI (làm bằng tay)

Các node cho Cách 2 (Fun Control):

```
LoadImage (baby.png)
  ├── CLIPVisionLoader → CLIPVisionEncode
LoadVideo (skeleton.mp4)
  └── GetVideoComponents       ← QUAN TRỌNG: convert VIDEO→IMAGE
CLIPLoader (UMT5) → CLIPTextEncode (positive + negative)
                                             │
WanFunControlToVideo ← nhận các input trên
  │
KSampler (steps=30, cfg=5, euler, simple)
  │
VAEDecode
  │
SaveImage (prefix=baby_dance_clip)
```

**Lưu ý**: `LoadVideo` output VIDEO, nhưng `WanFunControlToVideo` input `control_video` là IMAGE. Phải có `GetVideoComponents` ở giữa.

## Xử lý lỗi

| Vấn đề | Nguyên nhân | Fix |
|--------|-------------|-----|
| Clip = 0 frames | MPS OOM / random error | Tự retry 3 lần; chạy `--resume` |
| Timeout | Model loading chậm (MPS) | Script tự tăng timeout lên 600-3600s |
| ComfyUI crash | OOM / lỗi MPS | Tự detect và restart |
| Frame count sai | Wan output `4n+1` đã fix trong script | Kiểm tra `wk_len` formula |
| Tay mất/biến dạng | Skeleton không rõ / prompt thiếu | Dùng skeleton có màu + prompt "hands visible" |
| Video ngắn hơn audio | Frame count mismatch | Tăng `CLIP_DURATION` hoặc `FRAMES_PER_CLIP` |

## Files trong project

| File | Mô tả |
|------|-------|
| `make_baby_dance_wan.py` | Script chính — sinh skeleton, queue prompt, stitch |
| `HUONG_DAN.md` | Hướng dẫn chi tiết tiếng Việt |
| `README.md` | File này — tóm tắt cách làm |
| `sample_image/baby.png` | Ảnh em bé input |
| `sample_audio/Bimba Lolo Bong.wav` | Audio nhạc |
| `baby_dancing_wan.mp4` | Video kết quả |
| `baby_dance_run*.log` | Log các lần chạy |

## GPU Recommendations

| GPU | Config | VRAM | Time (32 clips) |
|-----|--------|------|-----------------|
| M2 Max (MPS) | 384p, 12fps, 5 steps | 32GB shared | ~3.5h |
| RTX 5070 Ti | 720p, 24fps, 30 steps | 16GB | ~30 min |
| RTX 4090 | 720p, 24fps, 30 steps | 24GB | ~15 min |
