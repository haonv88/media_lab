# Hướng dẫn sinh video em bé nhảy theo nhạc

## Kiến trúc tổng thể

```
Audio ──► chia clip ──► Wan Fun Control ──► render từng clip ──► ghép nối ──► video cuối
                            │
                    Skeleton control video
                    (sinh tự động, không cần reference)
```

**ComfyUI** được dùng làm backend rendering engine. Script này điều khiển ComfyUI qua REST API:
1. Start ComfyUI server (subprocess)
2. Queue prompt cho từng clip qua `POST /prompt`
3. Đợi kết quả qua `GET /history/{prompt_id}`
4. Collect ảnh output, ghép bằng ffmpeg

## Hai cách tiếp cận

### Cách 1: Prompt engineering (I2V thuần)
Dùng `WanImageToVideo` — sinh video từ 1 ảnh + prompt mô tả động tác.
- Ưu: Đơn giản, không cần control video
- Nhược: Không kiểm soát được chính xác động tác, hay bị mặt méo, body distort

### Cách 2: Skeleton control (Wan Fun Control) ★ Khuyến nghị
Dùng `WanFunControlToVideo` — sinh video từ ảnh + skeleton animation làm control.
- Ưu: Kiểm soát động tác chính xác, mặt ít bị méo hơn
- Nhược: Cần thêm model Fun Control (~13GB)

## Skeleton generator

Không cần DWPose hay video người thật. Script tự sinh skeleton animation bằng OpenCV:

- 17 keypoints (COCO format)
- 6 điệu nhảy luân phiên: wave_right, sway, step_lr, bounce, arms_swing, turn
- **Tay trái màu cyan, tay phải màu cam** — Wan phân biệt được left/right arm
- **Cổ tay (wrist) được đánh dấu vàng to (18px)** + 3 chấm phụ — Wan nhận biết vị trí bàn tay
- **Cánh tay luôn giữ ở bên ngoài thân** — tránh bị khuất, giảm lỗi mất tay

Quan trọng: không để cánh tay đi xuyên qua thân trong silhouette.
Mỗi điệu nhảy được hiệu chỉnh để tay luôn nằm bên ngoài đường viền cơ thể.

## Workflow ComfyUI

Các node chính cho Cách 2:

```
LoadImage (baby) ─────────────────────────────────────┐
  ├─► CLIPVisionEncode ──────────────────────────┐     │
LoadVideo (skeleton) ─► GetVideoComponents ──┐    │     │
                                              ▼    ▼     ▼
                                     WanFunControlToVideo
                                              │
                                         KSampler
                                              │
                                         VAEDecode
                                              │
                                        SaveImage
```

Lưu ý quan trọng: `LoadVideo` output type là `VIDEO`, nhưng `WanFunControlToVideo` 
input `control_video` là `IMAGE`. Phải có `GetVideoComponents` ở giữa để convert.

## Model cần tải

| Model | File | Dung lượng |
|-------|------|------------|
| Fun Control UNet (GGUF) | `wan2.1-fun-14b-control-Q6_K.gguf` | ~13 GB |
| Text Encoder (UMT5) | `umt5_xxl_fp8_e4m3fn_scaled.safetensors` | ~6.7 GB |
| VAE | `wan_2.1_vae.safetensors` | ~242 MB |
| CLIP Vision | `clip_vision_h.safetensors` | ~1.2 GB |

Đường dẫn (so với `ComfyUI/models/`):
- UNet → `unet/`
- Text Encoder → `text_encoders/`
- VAE → `vae/`
- CLIP Vision → `clip_vision/`

## Cách chạy

```bash
# Full quality — cần GPU ≥12GB VRAM
python3 make_baby_dance_wan.py

# Low memory — cho Mac MPS hoặc GPU 8-16GB
WAN_LOW_MEM=1 python3 make_baby_dance_wan.py

# Resume từ lần chạy trước
WAN_LOW_MEM=1 python3 make_baby_dance_wan.py --resume

# Chạy nền (tránh timeout khi SSH)
WAN_LOW_MEM=1 nohup python3 make_baby_dance_wan.py --resume > baby_dance.log 2>&1 &
```

## Cấu hình

Các biến môi trường:

| Biến | Tác dụng |
|------|----------|
| `WAN_LOW_MEM=1` | Giảm 720p→384p, 24fps→12fps, 30 steps→5 steps |

Trong script, các hằng số ở đầu file:

| Hằng số | Mặc định | LOW_MEM | Ghi chú |
|----------|----------|---------|---------|
| `W, H` | 720, 720 | 384, 384 | Độ phân giải đầu ra |
| `CLIP_DURATION` | 4s | 2s | Mỗi clip dài bao nhiêu giây |
| `FPS` | 24 | 12 | Số frame mỗi giây |
| `STEPS` | 30 | 5 | Số bước sampling |
| `FRAMES_PER_CLIP` | 96 | 24 | = CLIP_DURATION × FPS |

### Wan frame formula

Wan 2.1 GGUF output `((L-1)//4)*4+1` frames khi request `L` frames.
Ví dụ: request 24 → nhận 21. Request 25 → nhận 25.

Script tự động tính `wk_len` để actual >= target:

```python
k = (this_len + 2) // 4
wk_len = k * 4 + 1
```

Nếu cần chỉnh, sửa đoạn này trong `make_baby_dance_wan.py`.

## VRAM estimation

Công thức gần đúng cho Wan 2.1 14B với GGUF Q6_K:

- Model: ~10-12 GB (Q6_K)
- Attention buffer: ~2.5 GB cho 384²×24fr, ~40 GB cho 720²×96fr
- Tổng: ~15 GB (384p) hoặc ~55 GB (720p)

Với 16 GB VRAM:
- Nên dùng 384²×48fr hoặc 512²×24fr
- Hoặc dùng GGUF quantization thấp hơn (Q4_K_M)

## Prompt Engineering

Prompt quyết định chất lượng giữ tay và nhân vật. Nguyên tắc:

1. **Không dùng "baby"** — Wan hiểu là trẻ sơ sinh (đầu to, tay chân ngắn), gây lỗi anatomy. Dùng "preschool boy" / "4 years old child"
2. **Luôn nhắc "hands clearly visible", "both arms visible", "arms extended away from body"** — Wan cần được nhắc liên tục để không quên tay
3. **Negative prompt đầy đủ** — liệt kê tất cả lỗi tay có thể xảy ra: "missing hand, extra hand, fused fingers, deformed fingers, mutated hand, cropped arms, broken arm, floating hand, duplicate arm, extra arm"
4. **Thêm "stable character consistency"** — tránh biến dạng nhân vật giữa các clip
5. **Không dùng "camera spin/orbit"** — gây chóng mặt, mất nhân vật

## Prompt tham khảo

Positive template:
```
A cute 4-year-old preschool boy dancing happily in place,
full body visible, both arms clearly visible,
arms extended away from body, hands clearly visible, open palms,
realistic hands with five fingers, smooth arm movement,
natural human anatomy, accurate body proportions, cute smile,
stable character consistency, no motion blur,
static camera, cinematic lighting, soft daylight,
photorealistic, best quality
```

Negative template:
```
missing hand, extra hand, extra fingers, fused fingers,
deformed fingers, mutated hand, cropped arms,
broken arm, disconnected limb, missing limb,
floating hand, duplicate arm, extra arm,
bad anatomy, twisted body, warped body, deformed body,
low quality, blurry, motion artifacts,
frame inconsistency, character changing, identity drift,
distorted face, ugly, disfigured,
energetic dance, breakdance, fast dance,
camera spinning, camera orbit,
worst quality, low quality
```

## Troubleshooting

### Clip bị 0 frames
- Nguyên nhân: MPS OOM hoặc random execution error
- Script tự retry 3 lần; thêm `--resume` để chạy lại clip lỗi

### Timeout
- Mỗi clip có timeout = STEPS × wk_len × 0.5s + 120s (tối đa 30 phút)
- Nếu MPS quá chậm, tăng timeout trong hàm `wait_for_prompt`

### ComfyUI crash
- Script tự phát hiện và restart ComfyUI
- Nếu crash liên tục, giảm resolution hoặc frames

### Shell timeout (2h)
- Dùng `nohup` để chạy nền
- Hoặc chạy từng nửa: `--resume` sẽ bỏ qua clip đã hoàn thành

## Output

- `ComfyUI/output/clip_XXXX/` — từng clip (các file frame_00000.png ...)
- `ComfyUI/output/skeletons/` — skeleton control video
- `baby_dancing_wan.mp4` — video hoàn chỉnh (có audio)
- `ComfyUI/output/generation_progress.json` — checkpoint (dùng cho --resume)

## Tham khảo

- ComfyUI: https://github.com/comfyanonymous/ComfyUI
- Wan 2.1: https://github.com/Wan-Video/Wan2.1
- ComfyUI-GGUF: https://github.com/city96/ComfyUI-GGUF
- Wan Fun Control: https://huggingface.co/spaces/wan-video/Wan2.1-Fun-Control
