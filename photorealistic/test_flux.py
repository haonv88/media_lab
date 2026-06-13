"""Test Flux.1-schnell on MPS - one image generation"""
import torch, gc, time
from diffusers import FluxImg2ImgPipeline
from PIL import Image

DEVICE = "mps"
DTYPE = torch.bfloat16

print("Loading Flux.1-schnell (this will take a while + download)...")
t0 = time.time()

pipe = FluxImg2ImgPipeline.from_pretrained(
    "black-forest-labs/FLUX.1-schnell",
    torch_dtype=DTYPE,
)
pipe.enable_model_cpu_offload()
pipe.enable_attention_slicing()

print(f"Loaded in {time.time()-t0:.1f}s")
print(f"Memory allocated: {torch.mps.current_allocated_memory()/1024**3:.1f} GB")

base = Image.open("cinematic_assets_v1/_real_photos/01.jpg").convert("RGB").resize((1024, 1024))

prompt = "photorealistic cinematic shot of a young boy dreaming of a massive glowing futuristic stadium, warm golden hour light, shallow depth of field, hyperrealistic, 8K, cinematic lighting"

print("Generating...")
t1 = time.time()
image = pipe(
    prompt=prompt,
    image=base,
    strength=0.85,
    guidance_scale=0.0,
    num_inference_steps=4,
    max_sequence_length=256,
).images[0]
image.save("test_flux_output.jpg")
print(f"Generated in {time.time()-t1:.1f}s")
print(f"Saved: test_flux_output.jpg ({image.size})")
