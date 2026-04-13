import torch
import torch.nn.functional as F
import numpy as np
from abc import ABC, abstractmethod
from typing import Tuple, List

class BaseView(ABC):
    """Base class for view transformations"""
    @abstractmethod
    def view(self, image: torch.Tensor) -> torch.Tensor:
        """Apply the view transformation to an image"""
        pass

class IdentityView(BaseView):
    """Identity transformation (no change)"""
    def view(self, image: torch.Tensor) -> torch.Tensor:
        return image

class Rotate180View(BaseView):
    """Rotate image 180 degrees"""
    def view(self, image: torch.Tensor) -> torch.Tensor:
        return torch.rot90(image, k=2, dims=[-2, -1])

class RotateCWView(BaseView):
    """Rotate image 90 degrees clockwise"""
    def view(self, image: torch.Tensor) -> torch.Tensor:
        return torch.rot90(image, k=1, dims=[-2, -1])

class RotateCCWView(BaseView):
    """Rotate image 90 degrees counter-clockwise"""
    def view(self, image: torch.Tensor) -> torch.Tensor:
        return torch.rot90(image, k=-1, dims=[-2, -1])

class FlipView(BaseView):
    """Flip image horizontally"""
    def view(self, image: torch.Tensor) -> torch.Tensor:
        return torch.flip(image, dims=[-1])

class NegateView(BaseView):
    """Negate image colors"""
    def view(self, image: torch.Tensor) -> torch.Tensor:
        return -image

class SkewView(BaseView):
    """Skew image"""
    def __init__(self, skew_factor: float = 0.5):
        self.skew_factor = skew_factor

    def view(self, image: torch.Tensor) -> torch.Tensor:
        _, h, w = image.shape
        grid = F.affine_grid(
            torch.tensor([[[1, self.skew_factor, 0], [0, 1, 0]]], dtype=torch.float32),
            (1, 3, h, w),
            align_corners=False
        )
        return F.grid_sample(image.unsqueeze(0), grid, align_corners=False).squeeze(0)

def get_views(view_names: List[str]) -> List[BaseView]:
    """
    Get a list of view transformations based on their names.
    
    Args:
        view_names (List[str]): List of view names
        
    Returns:
        List[BaseView]: List of view transformation objects
    """
    view_map = {
        'identity': IdentityView(),
        'rotate_180': Rotate180View(),
        'rotate_cw': RotateCWView(),
        'rotate_ccw': RotateCCWView(),
        'flip': FlipView(),
        'negate': NegateView(),
        'skew': SkewView(),
    }
    
    return [view_map[name] for name in view_names] 