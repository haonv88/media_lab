import os, sys, json, time, importlib.util
from transformers import CLIPTokenizer

spec = importlib.util.spec_from_file_location(
    "prompts", os.path.join(os.path.dirname(__file__), "image_prompts_v1.py")
)
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
SCENES = mod.SCENES

OUT = os.path.join(os.path.dirname(__file__), "cinematic_assets_v1")
os.makedirs(OUT, exist_ok=True)

from diffusers import StableDiffusionPipeline, DPMSolverMultistepScheduler
import torch

device = "mps"
dtype = torch.float32

print("Loading SD 1.5 ...")
t0 = time.time()

MODEL_ID = "Lykon/dreamshaper-8"

scheduler = DPMSolverMultistepScheduler.from_pretrained(
    MODEL_ID,
    subfolder="scheduler",
    cache_dir=os.path.expanduser("~/.cache/huggingface"),
    algorithm_type="sde-dpmsolver++",
    solver_order=2,
    use_karras_sigmas=True,
)

pipe = StableDiffusionPipeline.from_pretrained(
    MODEL_ID,
    scheduler=scheduler,
    torch_dtype=dtype,
    cache_dir=os.path.expanduser("~/.cache/huggingface"),
    safety_checker=None,
    low_cpu_mem_usage=False,
)
pipe = pipe.to(device)

if hasattr(pipe, "enable_attention_slicing"):
    pipe.enable_attention_slicing()

tokenizer = CLIPTokenizer.from_pretrained("openai/clip-vit-base-patch32")

print(f"Loaded in {time.time()-t0:.1f}s")

NEGATIVE = ("text, watermark, logo, signature, blurry, low quality, distorted, "
            "bad anatomy, extra limbs, ugly, deformed, disfigured, malformed, "
            "mutated, weird, low contrast, oversaturated")

def count_tokens(text):
    return len(tokenizer.encode(text))

for idx, (start, end, fname, prompt) in enumerate(SCENES):
    outpath = os.path.join(OUT, fname)
    if os.path.exists(outpath):
        print(f"[{idx+1}/30] SKIP (exists): {fname}")
        continue

    ntok = count_tokens(prompt)
    if ntok > 75:
        print(f"  [WARN] {ntok} tokens (CLIP max 77), consider shortening")

    print(f"[{idx+1}/30] Generating: {fname} ({ntok} tokens)")
    t1 = time.time()

    gen = torch.Generator(device=device)
    seed = hash(fname + str(start)) % (2**31)
    gen.manual_seed(seed)

    result = pipe(
        prompt,
        negative_prompt=NEGATIVE,
        num_inference_steps=28,
        guidance_scale=7.5,
        height=480,
        width=832,
        generator=gen,
    )
    img = result.images[0]
    img.save(outpath, quality=95)
    elapsed = time.time() - t1
    print(f"  -> {fname} ({img.size[0]}x{img.size[1]}) in {elapsed:.1f}s")

print(f"\nDone! Generated {len(SCENES)} images in {OUT}")
