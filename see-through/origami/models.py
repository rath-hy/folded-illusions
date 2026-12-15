"""Loading the frozen diffusion model (Stable Diffusion 1.5) + tiny autoencoder.

Nothing here is trained: the diffusion model is a frozen image prior, and the
only thing we optimise is the printed sheet itself.
"""
from __future__ import annotations

import torch
from diffusers import AutoencoderTiny, DDIMScheduler, UNet2DConditionModel
from transformers import CLIPTextModel, CLIPTokenizer

SD_ID = "stable-diffusion-v1-5/stable-diffusion-v1-5"
TAESD_ID = "madebyollin/taesd"


def pick_device() -> tuple[str, torch.dtype]:
    if torch.cuda.is_available():
        return "cuda", torch.float16
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps", torch.float16
    return "cpu", torch.float32


class Prior:
    """Bundles tokenizer, text encoder, UNet, scheduler and TAESD."""

    def __init__(self, model_id: str = SD_ID, device: str | None = None, dtype: torch.dtype | None = None):
        d, dt = pick_device()
        self.device = device or d
        self.dtype = dtype or dt
        variant = "fp16"
        self.tokenizer = CLIPTokenizer.from_pretrained(model_id, subfolder="tokenizer")
        self.text_encoder = CLIPTextModel.from_pretrained(model_id, subfolder="text_encoder", variant=variant, torch_dtype=self.dtype).to(self.device)
        self.unet = UNet2DConditionModel.from_pretrained(model_id, subfolder="unet", variant=variant, torch_dtype=self.dtype).to(self.device)
        self.scheduler = DDIMScheduler.from_pretrained(model_id, subfolder="scheduler")
        self.vae = AutoencoderTiny.from_pretrained(TAESD_ID, torch_dtype=self.dtype).to(self.device)
        for m in (self.text_encoder, self.unet, self.vae):
            m.eval().requires_grad_(False)
        self.alphas = self.scheduler.alphas_cumprod.to(self.device)

    @torch.no_grad()
    def embed(self, prompts: list[str]) -> torch.Tensor:
        tok = self.tokenizer(prompts, padding="max_length", max_length=self.tokenizer.model_max_length, truncation=True, return_tensors="pt")
        return self.text_encoder(tok.input_ids.to(self.device))[0]

    @torch.no_grad()
    def eps(self, x_t: torch.Tensor, t: int, cond: torch.Tensor, uncond: torch.Tensor, guidance: float) -> torch.Tensor:
        """Classifier-free-guided noise prediction for a batch of latents."""
        B = x_t.shape[0]
        inp = torch.cat([x_t, x_t]).to(self.dtype)
        emb = torch.cat([uncond.expand(B, -1, -1), cond])
        tt = torch.full((2 * B,), t, device=self.device, dtype=torch.long)
        e = self.unet(inp, tt, encoder_hidden_states=emb).sample.float()
        e_u, e_c = e.chunk(2)
        return e_u + guidance * (e_c - e_u)

    @torch.no_grad()
    def decode(self, z: torch.Tensor) -> torch.Tensor:
        """latent -> image in [0, 1]"""
        x = self.vae.decode(z.to(self.dtype)).sample.float()
        return (x * 0.5 + 0.5).clamp(0, 1)

    @torch.no_grad()
    def encode(self, img: torch.Tensor) -> torch.Tensor:
        """image in [0, 1] -> latent"""
        return self.vae.encode((img * 2 - 1).to(self.dtype)).latents.float()
