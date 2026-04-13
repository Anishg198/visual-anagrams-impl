from visual_anagrams import VisualAnagrams
from views import get_views
import mediapy as mp

def main():
    # Replace with your Hugging Face token (or set HF_TOKEN environment variable)
    import os
    hf_token = os.environ.get("HF_TOKEN", "your_huggingface_token_here")
    
    # Initialize the visual anagrams generator
    generator = VisualAnagrams(hf_token=hf_token)
    
    # Define prompts and views
    prompts = [
        "painting of a snowy mountain village",
        "painting of a horse"
    ]
    
    views = get_views(['identity', 'rotate_180'])
    
    try:
        # Generate the illusion
        image_64, image_256, image_1024 = generator.generate_illusion(
            prompts=prompts,
            views=views,
            num_inference_steps=30,
            guidance_scale=10.0,
            noise_level=50
        )
        
        # Display the results
        print("64x64 images:")
        generator.display_images([image_64[0]], width=200)
        
        print("\n256x256 images:")
        generator.display_images([image_256[0]], width=400)
        
        print("\n1024x1024 images:")
        generator.display_images([image_1024[0]], width=600)
        
    finally:
        # Clean up
        generator.cleanup()

if __name__ == "__main__":
    main() 