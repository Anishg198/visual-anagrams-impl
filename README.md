# Visual Anagrams — Diffusion-Based Optical Illusions

An implementation of the paper **"Visual Anagrams: Generating Multi-View Optical Illusions with Diffusion Models"** (Geng et al., 2024).

> **Note**: This is not original research. All credit goes to the original authors. This repository is an independent implementation for educational purposes.

---

## What Are Visual Anagrams?

Visual anagrams are images that look like completely different scenes depending on how you view them — rotated 180°, flipped, negated, etc. This implementation uses the [DeepFloyd IF](https://huggingface.co/DeepFloyd/IF-I-L-v1.0) cascaded diffusion model to generate such illusions by averaging score estimates across multiple view-transformed copies of the latent image during the diffusion process.

For example, the same image can appear as:
- A **snowy mountain village** when viewed normally
- A **horse** when rotated 180°

---

## Paper Reference

```
Visual Anagrams: Generating Multi-View Optical Illusions with Diffusion Models
Daniel Geng, Inbum Park, Andrew Owens
CVPR 2024
https://arxiv.org/abs/2311.17919
```

Project page: https://dangeng.github.io/visual_anagrams/

---

## Requirements

- Python 3.9+
- CUDA-capable GPU (recommended: 24GB+ VRAM)
- A [HuggingFace](https://huggingface.co) account with access to [DeepFloyd IF](https://huggingface.co/DeepFloyd/IF-I-L-v1.0)

---

## Setup

```bash
# Clone the repo
git clone https://github.com/<your-username>/visual-anagrams-impl.git
cd visual-anagrams-impl

# Install dependencies
pip install -r requirements.txt

# Set your HuggingFace token
export HF_TOKEN=your_token_here
```

> You must accept the DeepFloyd IF model license on HuggingFace before using it.

---

## Usage

### Quick Start

```python
from visual_anagrams import VisualAnagrams
from views import get_views
import os

generator = VisualAnagrams(hf_token=os.environ["HF_TOKEN"])

prompts = [
    "painting of a snowy mountain village",
    "painting of a horse"
]
views = get_views(['identity', 'rotate_180'])

image_64, image_256, image_1024 = generator.generate_illusion(
    prompts=prompts,
    views=views,
    num_inference_steps=30,
    guidance_scale=10.0,
    noise_level=50
)
```

Or run the example script:

```bash
python example.py
```

---

## Supported Views

| View Name    | Transformation              |
|--------------|-----------------------------|
| `identity`   | No change                   |
| `rotate_180` | Rotate 180°                 |
| `rotate_cw`  | Rotate 90° clockwise        |
| `rotate_ccw` | Rotate 90° counter-clockwise|
| `flip`       | Horizontal flip             |
| `negate`     | Color negation              |
| `skew`       | Shear/skew transformation   |

---

## Project Structure

```
.
├── visual_anagrams.py   # Core generation class (VisualAnagrams)
├── views.py             # View transformation classes
├── example.py           # Usage example
├── DIPproject.ipynb     # Notebook with experiments and results
└── requirements.txt     # Python dependencies
```

---

## How It Works

The key idea (from the paper) is to run the diffusion denoising loop with **multiple score estimates in parallel**, one per view. At each timestep:

1. Apply each view transform to the current noisy latent.
2. Run the UNet to get a score estimate for each view+prompt pair.
3. Apply the **inverse** of each view to bring the estimates back to the original space.
4. **Average** all estimates to get the final denoising step.

This steers the image toward satisfying all prompts simultaneously — each from its corresponding viewpoint.

---

## Acknowledgements

- Original paper & code: [dangeng/visual_anagrams](https://github.com/dangeng/visual_anagrams)
- Diffusion backbone: [DeepFloyd IF](https://huggingface.co/DeepFloyd/IF-I-L-v1.0) by Stability AI & DeepFloyd
