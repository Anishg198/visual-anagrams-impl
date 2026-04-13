import gc
import torch
import mediapy as mp
import torchvision.transforms.functional as TF
from diffusers import DiffusionPipeline
from transformers import T5EncoderModel
from huggingface_hub import login
from typing import List, Tuple, Optional
import numpy as np

class VisualAnagrams:
    def __init__(self, hf_token: str, device: str = 'cuda'):
        """
        Initialize the VisualAnagrams class.
        
        Args:
            hf_token (str): Hugging Face access token
            device (str): Device to run the model on ('cuda' or 'cpu')
        """
        self.device = device
        self.hf_token = hf_token
        login(token=hf_token)
        
        # Initialize models as None, they'll be loaded when needed
        self.text_encoder = None
        self.stage_1 = None
        self.stage_2 = None
        self.stage_3 = None
        self.pipe = None

    def _flush_memory(self):
        """Clear GPU memory"""
        gc.collect()
        torch.cuda.empty_cache()

    def load_text_encoder(self):
        """Load the T5 text encoder"""
        self.text_encoder = T5EncoderModel.from_pretrained(
            "DeepFloyd/IF-I-L-v1.0",
            subfolder="text_encoder",
            device_map="auto",
            variant="fp16",
            torch_dtype=torch.float16,
        )

        self.pipe = DiffusionPipeline.from_pretrained(
            "DeepFloyd/IF-I-L-v1.0",
            text_encoder=self.text_encoder,
            unet=None
        )
        self.pipe = self.pipe.to(self.device)

    def encode_prompts(self, prompts: List[str]) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Encode text prompts into embeddings.
        
        Args:
            prompts (List[str]): List of text prompts
            
        Returns:
            Tuple[torch.Tensor, torch.Tensor]: Prompt embeddings and negative prompt embeddings
        """
        if self.pipe is None:
            self.load_text_encoder()
            
        prompt_embeds = [self.pipe.encode_prompt(prompt) for prompt in prompts]
        prompt_embeds, negative_prompt_embeds = zip(*prompt_embeds)
        prompt_embeds = torch.cat(prompt_embeds)
        negative_prompt_embeds = torch.cat(negative_prompt_embeds)
        
        # Clean up text encoder
        del self.text_encoder
        del self.pipe
        self._flush_memory()
        
        return prompt_embeds, negative_prompt_embeds

    def load_diffusion_models(self):
        """Load all three stages of the DeepFloyd IF model"""
        # Stage 1
        self.stage_1 = DiffusionPipeline.from_pretrained(
            "DeepFloyd/IF-I-L-v1.0",
            text_encoder=None,
            variant="fp16",
            torch_dtype=torch.float16,
        )
        self.stage_1.enable_model_cpu_offload()
        self.stage_1.to(self.device)

        # Stage 2
        self.stage_2 = DiffusionPipeline.from_pretrained(
            "DeepFloyd/IF-II-L-v1.0",
            text_encoder=None,
            variant="fp16",
            torch_dtype=torch.float16,
        )
        self.stage_2.enable_model_cpu_offload()
        self.stage_2.to(self.device)

        # Stage 3 (Stable Diffusion 4x Upscaler)
        self.stage_3 = DiffusionPipeline.from_pretrained(
            "stabilityai/stable-diffusion-x4-upscaler",
            torch_dtype=torch.float16
        )
        self.stage_3.enable_model_cpu_offload()
        self.stage_3 = self.stage_3.to(self.device)

    def generate_illusion(
        self,
        prompts: List[str],
        views: List[str],
        num_inference_steps: int = 30,
        guidance_scale: float = 10.0,
        noise_level: int = 50
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Generate a visual illusion using the given prompts and views.
        
        Args:
            prompts (List[str]): List of text prompts
            views (List[str]): List of view transformations to apply
            num_inference_steps (int): Number of denoising steps
            guidance_scale (float): Scale for classifier-free guidance
            noise_level (int): Noise level for stage 2
            
        Returns:
            Tuple[torch.Tensor, torch.Tensor, torch.Tensor]: Images at 64x64, 256x256, and 1024x1024 resolutions
        """
        # Encode prompts
        prompt_embeds, negative_prompt_embeds = self.encode_prompts(prompts)
        
        # Load diffusion models if not already loaded
        if self.stage_1 is None:
            self.load_diffusion_models()
            
        # Stage 1: Generate 64x64 image
        image_64 = self.stage_1(
            prompt_embeds=prompt_embeds,
            negative_prompt_embeds=negative_prompt_embeds,
            num_inference_steps=num_inference_steps,
            guidance_scale=guidance_scale,
            output_type="pt"
        ).images
        
        # Stage 2: Upsample to 256x256
        image_256 = self.stage_2(
            image=image_64,
            prompt_embeds=prompt_embeds,
            negative_prompt_embeds=negative_prompt_embeds,
            num_inference_steps=num_inference_steps,
            guidance_scale=guidance_scale,
            noise_level=noise_level,
            output_type="pt"
        ).images
        
        # Stage 3: Upsample to 1024x1024
        image_1024 = self.stage_3(
            prompt=prompts[0],
            image=image_256,
            noise_level=0,
            output_type="pt"
        ).images
        image_1024 = image_1024 * 2 - 1
        
        return image_64, image_256, image_1024

    @staticmethod
    def im_to_np(im: torch.Tensor) -> np.ndarray:
        """Convert torch tensor to numpy array for display"""
        im = (im / 2 + 0.5).clamp(0, 1)
        im = im.detach().cpu().permute(1, 2, 0).numpy()
        im = (im * 255).round().astype("uint8")
        return im

    def display_images(self, images: List[torch.Tensor], width: Optional[int] = None):
        """Display images using mediapy"""
        np_images = [self.im_to_np(img) for img in images]
        mp.show_images(np_images, width=width)

    def cleanup(self):
        """Clean up all models and free memory"""
        del self.stage_1
        del self.stage_2
        del self.stage_3
        self._flush_memory() 