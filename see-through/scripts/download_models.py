from huggingface_hub import snapshot_download
p1 = snapshot_download("stable-diffusion-v1-5/stable-diffusion-v1-5",
    allow_patterns=["model_index.json", "scheduler/*", "text_encoder/config.json", "text_encoder/model.fp16.safetensors",
                    "tokenizer/*", "unet/config.json", "unet/diffusion_pytorch_model.fp16.safetensors"])
print("sd15", p1)
p2 = snapshot_download("madebyollin/taesd")
print("taesd", p2)
