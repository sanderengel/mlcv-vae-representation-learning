import math
import torch
import torch.nn as nn
from collections.abc import Sequence
from abc import ABC, abstractmethod

from vae.models.blocks import ConvEncoder, ConvDecoder


class BaseAutoencoder(nn.Module, ABC):
    def __init__(
            self,
            in_channels: int = 1,
            hidden_channels: Sequence[int] = (32, 64),
            num_res_blocks: int = 0,
            image_size: int = 28
        ):
        super().__init__()
        self.encoder = ConvEncoder(in_channels=in_channels, hidden_channels=hidden_channels, num_res_blocks=num_res_blocks)
        self.decoder = ConvDecoder(out_channels=in_channels, hidden_channels=hidden_channels, num_res_blocks=num_res_blocks)
        
        n_layers = len(hidden_channels)
        if image_size % 2**n_layers != 0:
            raise ValueError(
                f"image_size ({image_size}) must be divisible by 2**{n_layers} "
                f"for {n_layers} encoder layers"
            )
        
        size = image_size // 2 ** len(hidden_channels)   # each layer halves H and W
        self.feat_shape = (self.encoder.out_channels, size, size)   # (64, 7, 7)
        self.feat_dim = math.prod(self.feat_shape)


    @abstractmethod
    def encode(self, x: torch.Tensor) -> torch.Tensor | tuple[torch.Tensor, ...]:
        """Encode images (B, C, H, W) into the model-specific latent representation."""

    @abstractmethod
    def decode(self, z: torch.Tensor) -> torch.Tensor:
        """Decode latents into image logits (B, C, H, W)."""

    @abstractmethod
    def reconstruct(self, x: torch.Tensor) -> torch.Tensor:
        """Deterministically reconstruct images (B, C, H, W); return image logits (B, C, H, W)."""

    @abstractmethod
    def latents(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        """Deterministically encode images (B, C, H, W); return named latents to cache, batch-first."""

    @abstractmethod
    def forward(self, x: torch.Tensor) -> dict:
        """Run encode-decode; return a dict with at least 'x_logits' plus extras needed by 'loss'."""

    @abstractmethod
    def loss(self, x: torch.Tensor, out: dict) -> dict:
        """Compute losses from 'forward' output; return a dict with 'loss' plus components for logging."""
