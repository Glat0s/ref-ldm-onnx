"""Self-contained VectorQuantizer2 fallback (compatible with taming-transformers checkpoints).

Uses standard MatMul instead of Einsum so the module exports cleanly to ONNX,
TensorRT, and TensorRT-RTX without external ``taming-transformers`` dependencies.
"""

import numpy as np
import torch
import torch.nn as nn


class VectorQuantizer2(nn.Module):
    """Drop-in equivalent of ``taming.modules.vqvae.quantize.VectorQuantizer2``."""

    def __init__(
        self,
        n_e: int,
        e_dim: int,
        beta: float,
        remap=None,
        unknown_index: str = "random",
        sane_index_shape: bool = False,
        legacy: bool = True,
    ):
        super().__init__()
        self.n_e = n_e
        self.e_dim = e_dim
        self.beta = beta
        self.legacy = legacy

        self.embedding = nn.Embedding(self.n_e, self.e_dim)
        self.embedding.weight.data.uniform_(-1.0 / self.n_e, 1.0 / self.n_e)

        self.remap = remap
        if self.remap is not None:
            self.register_buffer("used", torch.tensor(np.load(self.remap)))
            self.re_embed = self.used.shape[0]
            self.unknown_index = unknown_index
            if self.unknown_index == "extra":
                self.unknown_index = self.re_embed
                self.re_embed = self.re_embed + 1
        else:
            self.re_embed = n_e

        self.sane_index_shape = sane_index_shape

    def forward(self, z, temp=None, rescale_logits=False, return_logits=False):
        assert temp is None or temp == 1.0, "Only for interface compatible with Gumbel"
        assert not rescale_logits, "Only for interface compatible with Gumbel"
        assert not return_logits, "Only for interface compatible with Gumbel"

        # (B, C, H, W) -> (B, H, W, C) -> (B*H*W, C)
        b, c, h, w = z.shape
        z_bhwc = z.permute(0, 2, 3, 1).contiguous()
        z_flat = z_bhwc.reshape(-1, self.e_dim)

        # Squared Euclidean distances: ||z||^2 + ||e||^2 - 2 * z @ e^T
        e_w = self.embedding.weight
        d = (
            torch.sum(z_flat * z_flat, dim=1, keepdim=True)
            + torch.sum(e_w * e_w, dim=1)
            - 2.0 * torch.matmul(z_flat, e_w.t())
        )

        min_encoding_indices = torch.argmin(d, dim=1)
        z_q = self.embedding(min_encoding_indices).reshape(b, h, w, c)

        if self.training:
            if not self.legacy:
                loss = self.beta * torch.mean((z_q.detach() - z_bhwc) ** 2) + torch.mean(
                    (z_q - z_bhwc.detach()) ** 2
                )
            else:
                loss = torch.mean((z_q.detach() - z_bhwc) ** 2) + self.beta * torch.mean(
                    (z_q - z_bhwc.detach()) ** 2
                )
            z_q = z_bhwc + (z_q - z_bhwc).detach()
        else:
            loss = None

        z_q = z_q.permute(0, 3, 1, 2).contiguous()

        if self.sane_index_shape:
            min_encoding_indices = min_encoding_indices.reshape(b, h, w)

        return z_q, loss, (None, None, min_encoding_indices)

    def get_codebook_entry(self, indices, shape):
        z_q = self.embedding(indices)
        if shape is not None:
            z_q = z_q.view(shape)
            z_q = z_q.permute(0, 3, 1, 2).contiguous()
        return z_q
