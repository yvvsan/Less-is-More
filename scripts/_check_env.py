import importlib.metadata as m
mods = ['diffusers','transformers','accelerate','peft','huggingface_hub','safetensors',
        'torch','torchvision','bitsandbytes','xformers','einops','omegaconf','imageio',
        'decord','open_clip_torch','ftfy','sentencepiece','opencv-python','prodigyopt','optimi']
print('--- installed versions ---')
for x in mods:
    try:
        print(f'{x:18s} {m.version(x)}')
    except m.PackageNotFoundError:
        print(f'{x:18s} MISSING')
