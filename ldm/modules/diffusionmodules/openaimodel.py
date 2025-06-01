from abc import abstractmethod
from functools import partial
import math
from typing import Iterable, Dict, Optional # Added Dict, Optional

import torch
from torch.jit import Final # Import Final
import numpy as np
import torch as th # Use th consistently
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange

from ldm.modules.diffusionmodules.util import (
    checkpoint,
    conv_nd,
    linear,
    avg_pool_nd,
    zero_module,
    normalization,
    timestep_embedding,
)
from ldm.modules.attention import SpatialTransformer # Ensure this is the correct SpatialTransformer if used
from ldm import cache_kv


# dummy replace
def convert_module_to_f16(x):
    pass

def convert_module_to_f32(x):
    pass


## go
class AttentionPool2d(nn.Module):
    """
    Adapted from CLIP: https://github.com/openai/CLIP/blob/main/clip/model.py
    """

    def __init__(
        self,
        spacial_dim: int,
        embed_dim: int,
        num_heads_channels: int,
        output_dim: int = None,
    ):
        super().__init__()
        self.positional_embedding = nn.Parameter(th.randn(embed_dim, spacial_dim ** 2 + 1) / embed_dim ** 0.5)
        self.qkv_proj = conv_nd(1, embed_dim, 3 * embed_dim, 1)
        self.c_proj = conv_nd(1, embed_dim, output_dim or embed_dim, 1)
        self.num_heads = embed_dim // num_heads_channels
        self.attention = QKVAttention(self.num_heads) 

    def forward(self, x):
        b, c, *_spatial = x.shape
        x = x.reshape(b, c, -1)  # NC(HW)
        x = th.cat([x.mean(dim=-1, keepdim=True), x], dim=-1)  # NC(HW+1)
        x = x + self.positional_embedding[None, :, :].to(x.dtype)  # NC(HW+1)
        x = self.qkv_proj(x)
        x = self.attention(x) 
        x = self.c_proj(x)
        return x[:, :, 0]


class TimestepBlock(nn.Module):
    @abstractmethod
    def forward(self, x, emb):
        """
        Apply the module to `x` given `emb` timestep embeddings.
        """

class TimestepEmbedSequential(nn.Sequential, TimestepBlock):
    """
    A sequential module that passes timestep embeddings to the children that
    support it as an extra input.
    MODIFIED to pass external_kv_map and flags.
    """
    def forward(self, x, emb, context=None,
                external_kv_map: Optional[Dict[str, Dict[str, th.Tensor]]] = None,
                use_reference_exclusive_path_globally: Optional[th.Tensor] = None, 
                is_ref_pass_for_attention: Optional[th.Tensor] = None, 
                module_block_name: str = ""): 

        for i, layer in enumerate(self):
            current_external_kv_for_sublayer = None
            current_exclusive_path_for_sublayer = use_reference_exclusive_path_globally # Pass global as default

            # Default flags to False tensors if None
            if use_reference_exclusive_path_globally is None:
                use_reference_exclusive_path_globally = torch.tensor(False, device=x.device, dtype=torch.bool)
            if is_ref_pass_for_attention is None:
                is_ref_pass_for_attention = torch.tensor(False, device=x.device, dtype=torch.bool)
            
            if isinstance(layer, AttentionBlock):
                attention_module_member_name = None
                # Find the QKVAttentionLegacy module within AttentionBlock (usually named 'attention')
                for name, child_module in layer.named_children():
                    if isinstance(child_module, QKVAttentionLegacy):
                        attention_module_member_name = name
                        break
                
                if attention_module_member_name:
                    # Construct the full path name for map lookup.
                    # module_block_name is like "input_blocks.0", i is index in this TimestepEmbedSequential
                    qkv_module_path = f"{module_block_name}.{i}.{attention_module_member_name}"

                    if external_kv_map and qkv_module_path in external_kv_map:
                        kv_entry = external_kv_map[qkv_module_path]
                        # Ensure K/V are tensors, even if None from map (QKVAttentionLegacy handles None)
                        current_external_kv_for_sublayer = {'k': kv_entry.get('k'), 'v': kv_entry.get('v')}
                        
                        # For ONNX, use_reference_exclusive_path_globally is already a tensor.
                        # If per-layer override from map was intended (not current):
                        # map_exclusive_path = kv_entry.get('use_exclusive_path') 
                        # if map_exclusive_path is not None:
                        #    current_exclusive_path_for_sublayer = torch.tensor(map_exclusive_path, device=x.device, dtype=torch.bool)
                
                x = layer(x, external_kv_for_attention=current_external_kv_for_sublayer,
                          use_reference_exclusive_path_for_attention=current_exclusive_path_for_sublayer, # Pass the (possibly global) tensor
                          is_ref_pass_for_attention=is_ref_pass_for_attention) # Pass the tensor
            
            elif isinstance(layer, SpatialTransformer):
                # SpatialTransformer might contain AttentionBlocks internally.
                # Proper propagation requires modifying SpatialTransformer or using a global context/setter for K/V.
                # For now, it doesn't consume these new args directly.
                x = layer(x, context)
            elif isinstance(layer, TimestepBlock): # e.g. ResBlock
                x = layer(x, emb)
            else:
                x = layer(x)
        return x


class Upsample(nn.Module):
    def __init__(self, channels, use_conv, dims=2, out_channels=None, padding=1):
        super().__init__()
        self.channels = channels
        self.out_channels = out_channels or channels
        self.use_conv = use_conv
        self.dims = dims
        if use_conv:
            self.conv = conv_nd(dims, self.channels, self.out_channels, 3, padding=padding)

    def forward(self, x):
        assert x.shape[1] == self.channels
        if self.dims == 3:
            x = F.interpolate(
                x, (x.shape[2], x.shape[3] * 2, x.shape[4] * 2), mode="nearest"
            )
        else:
            x = F.interpolate(x, scale_factor=2, mode="nearest")
        if self.use_conv:
            x = self.conv(x)
        return x

class TransposedUpsample(nn.Module):
    def __init__(self, channels, out_channels=None, ks=5):
        super().__init__()
        self.channels = channels
        self.out_channels = out_channels or channels
        self.up = nn.ConvTranspose2d(self.channels,self.out_channels,kernel_size=ks,stride=2)
    def forward(self,x):
        return self.up(x)

class Downsample(nn.Module):
    def __init__(self, channels, use_conv, dims=2, out_channels=None,padding=1):
        super().__init__()
        self.channels = channels
        self.out_channels = out_channels or channels
        self.use_conv = use_conv
        self.dims = dims
        stride = 2 if dims != 3 else (1, 2, 2)
        if use_conv:
            self.op = conv_nd(
                dims, self.channels, self.out_channels, 3, stride=stride, padding=padding
            )
        else:
            assert self.channels == self.out_channels
            self.op = avg_pool_nd(dims, kernel_size=stride, stride=stride)
    def forward(self, x):
        assert x.shape[1] == self.channels
        return self.op(x)

class ResBlock(TimestepBlock):
    def __init__(
        self,
        channels,
        emb_channels,
        dropout,
        out_channels=None,
        use_conv=False,
        use_scale_shift_norm=False,
        dims=2,
        use_checkpoint=False,
        up=False,
        down=False,
    ):
        super().__init__()
        self.channels = channels
        self.emb_channels = emb_channels
        self.dropout = dropout
        self.out_channels = out_channels or channels
        self.use_conv = use_conv
        self.use_checkpoint = use_checkpoint
        self.use_scale_shift_norm = use_scale_shift_norm

        self.in_layers = nn.Sequential(
            normalization(channels),
            nn.SiLU(),
            conv_nd(dims, channels, self.out_channels, 3, padding=1),
        )
        self.updown = up or down
        if up:
            self.h_upd = Upsample(channels, False, dims)
            self.x_upd = Upsample(channels, False, dims)
        elif down:
            self.h_upd = Downsample(channels, False, dims)
            self.x_upd = Downsample(channels, False, dims)
        else:
            self.h_upd = self.x_upd = nn.Identity()

        self.emb_layers = nn.Sequential(
            nn.SiLU(),
            linear(
                emb_channels,
                2 * self.out_channels if use_scale_shift_norm else self.out_channels,
            ),
        )
        self.out_layers = nn.Sequential(
            normalization(self.out_channels),
            nn.SiLU(),
            nn.Dropout(p=dropout),
            zero_module(
                conv_nd(dims, self.out_channels, self.out_channels, 3, padding=1)
            ),
        )
        if self.out_channels == channels:
            self.skip_connection = nn.Identity()
        elif use_conv:
            self.skip_connection = conv_nd(
                dims, channels, self.out_channels, 3, padding=1
            )
        else:
            self.skip_connection = conv_nd(dims, channels, self.out_channels, 1)
    def forward(self, x, emb):
        return checkpoint(
            self._forward, (x, emb), self.parameters(), self.use_checkpoint
        )
    def _forward(self, x, emb):
        if self.updown:
            in_rest, in_conv = self.in_layers[:-1], self.in_layers[-1]
            h = in_rest(x)
            h = self.h_upd(h)
            x = self.x_upd(x)
            h = in_conv(h)
        else:
            h = self.in_layers(x)
        emb_out = self.emb_layers(emb).type(h.dtype)
        while len(emb_out.shape) < len(h.shape):
            emb_out = emb_out[..., None]
        if self.use_scale_shift_norm:
            out_norm, out_rest = self.out_layers[0], self.out_layers[1:]
            scale, shift = th.chunk(emb_out, 2, dim=1)
            h = out_norm(h) * (1 + scale) + shift
            h = out_rest(h)
        else:
            h = h + emb_out
            h = self.out_layers(h)
        return self.skip_connection(x) + h

def count_flops_attn(model, _x, y): 
    b, c, *spatial = y[0].shape
    num_spatial = int(np.prod(spatial))
    matmul_ops = 2 * b * (num_spatial ** 2) * c
    model.total_ops += th.DoubleTensor([matmul_ops])


class QKVAttentionLegacy(nn.Module):
    n_heads: Final[int] 

    def __init__(self, n_heads):
        super().__init__()
        self.n_heads = n_heads 
        self.register_buffer('baked_k', None, persistent=False) 
        self.register_buffer('baked_v', None, persistent=False) 

    def bake_kv(self, k_tensor_list: list, v_tensor_list: list):
        if not k_tensor_list or not v_tensor_list:
            if hasattr(self, 'baked_k'): del self.baked_k
            if hasattr(self, 'baked_v'): del self.baked_v
            self.register_buffer('baked_k', None, persistent=False)
            self.register_buffer('baked_v', None, persistent=False)
            return

        concatenated_k = th.cat(k_tensor_list, dim=-1).detach().clone()
        concatenated_v = th.cat(v_tensor_list, dim=-1).detach().clone()
        
        self.register_buffer('baked_k', concatenated_k, persistent=True) 
        self.register_buffer('baked_v', concatenated_v, persistent=True)

    def forward(self, qkv: th.Tensor, external_k: Optional[th.Tensor]=None, external_v: Optional[th.Tensor]=None,
                use_reference_exclusive_path: Optional[th.Tensor] = None, 
                is_ref_pass: Optional[th.Tensor] = None) -> th.Tensor:
        
        # Ensure flags are tensors and default to False if None
        if is_ref_pass is None:
            is_ref_pass = torch.tensor(False, device=qkv.device, dtype=torch.bool)
        elif not isinstance(is_ref_pass, torch.Tensor): # Convert if bool
             is_ref_pass = torch.tensor(is_ref_pass, device=qkv.device, dtype=torch.bool)


        if use_reference_exclusive_path is None:
            use_reference_exclusive_path = torch.tensor(False, device=qkv.device, dtype=torch.bool)
        elif not isinstance(use_reference_exclusive_path, torch.Tensor): # Convert if bool
            use_reference_exclusive_path = torch.tensor(use_reference_exclusive_path, device=qkv.device, dtype=torch.bool)


        actual_batch_size, width, length = qkv.shape
        # This assertion must use self.n_heads which is Final.
        if not (width % (3 * self.n_heads) == 0):
             raise ValueError(f"QKVAttentionLegacy: width {width} not divisible by {3 * self.n_heads} for n_heads {self.n_heads}")
        ch_per_head = width // (3 * self.n_heads)
        
        q_input, k_input_from_latent, v_input_from_latent = qkv.reshape(
            actual_batch_size * self.n_heads, ch_per_head * 3, length
        ).split(ch_per_head, dim=1)
        
        scale = 1 / math.sqrt(math.sqrt(ch_per_head)) # Python float is fine for scale

        final_k, final_v = k_input_from_latent, v_input_from_latent # Default to self-attention

        # Branch for is_ref_pass (K/V generation) - This branch is NOT taken for ONNX export of denoising UNet
        # It's primarily for PyTorch training/ K/V extraction scripts.
        # For ONNX export, is_ref_pass will be torch.tensor(False).
        # We need to be careful if TorchScript tries to trace this due to Optional[Tensor].
        # Using `if is_ref_pass == torch.tensor(True, ...)` for explicit comparison.
        # For ONNX `If` node generation, use the tensor directly in the `if` condition.
        # Add a trivial operation to ensure the input tensor is used in the graph to prevent pruning.
        q_input = q_input + 0.0 * is_ref_pass.float() # Ensure is_ref_pass is used

        if is_ref_pass: # Direct use of scalar boolean tensor for ONNX If op
            if hasattr(cache_kv, 'mode') and cache_kv.mode == 'save':
                k_to_cache = k_input_from_latent.detach().clone()
                v_to_cache = v_input_from_latent.detach().clone()
                if id(self) not in cache_kv.k: cache_kv.k[id(self)] = []
                if id(self) not in cache_kv.v: cache_kv.v[id(self)] = []
                cache_kv.k[id(self)].append(k_to_cache)
                cache_kv.v[id(self)].append(v_to_cache)
            # For 'save' pass (K/V generation), final_k and final_v remain k_input_from_latent, v_input_from_latent (self-attention on ref)
        else: # Denoising pass (is_ref_pass is False)
            q_input = q_input + 0.0 * use_reference_exclusive_path.float() # Ensure use_reference_exclusive_path is used
            has_reference_kv_available = False
            ref_k_to_use, ref_v_to_use = None, None

            if external_k is not None and external_v is not None:
                has_reference_kv_available = True
                # external_k/v are [n_heads, ch_per_head, T_ref_len]. Repeat for batch.
                ref_k_to_use = external_k.repeat(actual_batch_size, 1, 1).to(q_input.device)
                ref_v_to_use = external_v.repeat(actual_batch_size, 1, 1).to(q_input.device)
            elif self.baked_k is not None and self.baked_v is not None: 
                has_reference_kv_available = True
                ref_k_to_use = self.baked_k.repeat(actual_batch_size, 1, 1).to(q_input.device)
                ref_v_to_use = self.baked_v.repeat(actual_batch_size, 1, 1).to(q_input.device)

            if has_reference_kv_available:
                # use_reference_exclusive_path is a scalar boolean tensor.
                # To make this branch dynamically for ONNX, use torch.where.
                # If True: final_k = ref_k_to_use
                # If False: final_k = cat(k_input_from_latent, ref_k_to_use)
                # This is complex because cat changes shape, which torch.where doesn't handle easily.
                # The Python `if` will bake one path. With do_constant_folding=False, the input flag
                # will be in ONNX graph, but this QKVAttentionLegacy node will not use it dynamically.
                # This means the ONNX model will always behave as if use_reference_exclusive_path was its trace-time value.
                if use_reference_exclusive_path: # Direct use of scalar boolean tensor
                    final_k, final_v = ref_k_to_use, ref_v_to_use
                else:
                    final_k = th.cat([k_input_from_latent, ref_k_to_use], dim=-1)
                    final_v = th.cat([v_input_from_latent, ref_v_to_use], dim=-1)
            # Else: no ref K/V, final_k/v remain k_input_from_latent/v_input_from_latent (self-attention)
        
        weight = th.einsum(
            "bct,bcs->bts", q_input * scale, final_k * scale
        ) # q_input always from current x
        weight = th.softmax(weight.float(), dim=-1).type(weight.dtype) 
        a = th.einsum("bts,bcs->bct", weight, final_v)
        
        return a.reshape(actual_batch_size, -1, length)

    @staticmethod
    def count_flops(model, _x, y): # pragma: no cover
        return count_flops_attn(model, _x, y)

class QKVAttention(nn.Module):
    def __init__(self, n_heads):
        super().__init__()
        self.n_heads = n_heads
    def forward(self, qkv):
        bs, width, length = qkv.shape
        assert width % (3 * self.n_heads) == 0
        ch = width // (3 * self.n_heads)
        q, k, v = qkv.chunk(3, dim=1)
        scale = 1 / math.sqrt(math.sqrt(ch))
        weight = th.einsum(
            "bct,bcs->bts",
            (q * scale).view(bs * self.n_heads, ch, length),
            (k * scale).view(bs * self.n_heads, ch, length),
        ) 
        weight = th.softmax(weight.float(), dim=-1).type(weight.dtype)
        a = th.einsum("bts,bcs->bct", weight, v.reshape(bs * self.n_heads, ch, length))
        return a.reshape(bs, -1, length)
    @staticmethod
    def count_flops(model, _x, y):
        return count_flops_attn(model, _x, y)


class AttentionBlock(nn.Module):
    def __init__(
        self,
        channels,
        num_heads=1,
        num_head_channels=-1,
        use_checkpoint=False,
        use_new_attention_order=False, 
    ):
        super().__init__()
        self.channels = channels
        if num_head_channels == -1:
            self.num_heads = num_heads
        else:
            assert (
                channels % num_head_channels == 0
            ), f"q,k,v channels {channels} is not divisible by num_head_channels {num_head_channels}"
            self.num_heads = channels // num_head_channels
        self.use_checkpoint = use_checkpoint
        self.norm = normalization(channels)
        self.qkv = conv_nd(1, channels, channels * 3, 1)
        if use_new_attention_order:
            self.attention = QKVAttention(self.num_heads) 
        else:
            self.attention = QKVAttentionLegacy(self.num_heads) 

        self.proj_out = zero_module(conv_nd(1, channels, channels, 1))

    def forward(self, x,
                external_kv_for_attention: Optional[Dict[str, th.Tensor]] = None, # Renamed for clarity
                use_reference_exclusive_path_for_attention: Optional[th.Tensor] = None, 
                is_ref_pass_for_attention: Optional[th.Tensor] = None): 
        
        # Default flags to False tensors if None
        if is_ref_pass_for_attention is None:
            is_ref_pass_for_attention = torch.tensor(False, device=x.device, dtype=torch.bool)
        elif not isinstance(is_ref_pass_for_attention, torch.Tensor):
            is_ref_pass_for_attention = torch.tensor(is_ref_pass_for_attention, device=x.device, dtype=torch.bool)

        if use_reference_exclusive_path_for_attention is None:
            use_reference_exclusive_path_for_attention = torch.tensor(False, device=x.device, dtype=torch.bool)
        elif not isinstance(use_reference_exclusive_path_for_attention, torch.Tensor):
            use_reference_exclusive_path_for_attention = torch.tensor(use_reference_exclusive_path_for_attention, device=x.device, dtype=torch.bool)
            
        return checkpoint(self._forward, (x, external_kv_for_attention, use_reference_exclusive_path_for_attention, is_ref_pass_for_attention), self.parameters(), self.use_checkpoint)

    def _forward(self, x, external_kv_for_attention: Optional[Dict[str, th.Tensor]],
                 use_reference_exclusive_path_for_attention: Optional[th.Tensor], 
                 is_ref_pass_for_attention: Optional[th.Tensor]): 
        b, c, *spatial = x.shape
        x_reshaped = x.reshape(b, c, -1) 
        
        norm_x = self.norm(x_reshaped)
        qkv_val = self.qkv(norm_x) 
        
        h = th.zeros_like(x_reshaped) 
        
        if isinstance(self.attention, QKVAttentionLegacy):
            ext_k, ext_v = None, None
            if external_kv_for_attention: 
                ext_k = external_kv_for_attention.get('k')
                ext_v = external_kv_for_attention.get('v')
            
            h = self.attention(qkv_val, external_k=ext_k, external_v=ext_v,
                               use_reference_exclusive_path=use_reference_exclusive_path_for_attention,
                               is_ref_pass=is_ref_pass_for_attention)
        elif isinstance(self.attention, QKVAttention): 
             h = self.attention(qkv_val)
        else:
            raise TypeError(f"Unexpected attention type: {type(self.attention)}")

        h = self.proj_out(h)
        return (x_reshaped + h).reshape(b, c, *spatial)


class UNetModel(nn.Module):
    def __init__(
        self,
        image_size,
        in_channels,
        model_channels,
        out_channels,
        num_res_blocks,
        attention_resolutions,
        dropout=0,
        channel_mult=(1, 2, 4, 8),
        conv_resample=True,
        dims=2,
        num_classes=None,
        use_ref_emb=False, 
        use_checkpoint=False,
        use_fp16=False,
        num_heads=-1,
        num_head_channels=-1,
        num_heads_upsample=-1,
        use_scale_shift_norm=False,
        resblock_updown=False,
        use_new_attention_order=False,
        use_spatial_transformer=False,
        transformer_depth=1,
        context_dim=None,
        n_embed=None,
        spatial_transformer_classname='SpatialTransformer',
        spatial_transformer_kwargs={},
        cross_attention_resolutions=None,
        legacy=True, 
    ):
        super().__init__()
        if use_spatial_transformer:
            spatial_transformer_class = globals()[spatial_transformer_classname]
        if cross_attention_resolutions is None:
            cross_attention_resolutions = attention_resolutions

        if context_dim is not None:
            assert use_spatial_transformer, 'context_dim requires use_spatial_transformer'
            from omegaconf.listconfig import ListConfig
            if type(context_dim) == ListConfig:
                context_dim = list(context_dim)

        if num_heads_upsample == -1:
            num_heads_upsample = num_heads
        if num_heads == -1 and num_head_channels == -1: 
             raise ValueError("Either num_heads or num_head_channels must be set.")
        if num_head_channels != -1 and num_heads != -1:
            print(f"Warning: Both num_heads ({num_heads}) and num_head_channels ({num_head_channels}) are set. num_head_channels will take precedence.")
            num_heads = -1 

        self.image_size = image_size
        self.in_channels = in_channels
        self.model_channels = model_channels
        self.out_channels = out_channels
        self.num_res_blocks = num_res_blocks
        self.attention_resolutions = attention_resolutions
        self.dropout = dropout
        self.channel_mult = channel_mult
        self.conv_resample = conv_resample
        self.num_classes = num_classes
        self.use_checkpoint = use_checkpoint
        self.dtype = th.float16 if use_fp16 else th.float32
        self.num_heads = num_heads
        self.num_head_channels = num_head_channels
        self.num_heads_upsample = num_heads_upsample
        self.predict_codebook_ids = n_embed is not None

        time_embed_dim = model_channels * 4
        self.time_embed = nn.Sequential(
            linear(model_channels, time_embed_dim),
            nn.SiLU(),
            linear(time_embed_dim, time_embed_dim),
        )

        if self.num_classes is not None:
            self.label_emb = nn.Embedding(num_classes, time_embed_dim)
        
        self.use_ref_emb = use_ref_emb 
        if self.use_ref_emb: 
            self.ref_emb = nn.parameter.Parameter(th.zeros(1, time_embed_dim))
        else:
            self.ref_emb = None 

        self.input_blocks = nn.ModuleList(
            [
                TimestepEmbedSequential(
                    conv_nd(dims, in_channels, model_channels, 3, padding=1)
                )
            ]
        )
        self._feature_size = model_channels
        input_block_chans = [model_channels]
        ch = model_channels
        ds = 1
        for level, mult in enumerate(channel_mult):
            for i_block in range(num_res_blocks): 
                layers = [
                    ResBlock(
                        ch,
                        time_embed_dim,
                        dropout,
                        out_channels=mult * model_channels,
                        dims=dims,
                        use_checkpoint=use_checkpoint,
                        use_scale_shift_norm=use_scale_shift_norm,
                    )
                ]
                ch = mult * model_channels
                if ds in attention_resolutions:
                    if num_head_channels == -1: 
                        dim_head = ch // num_heads
                        num_heads_calculated = num_heads
                    else: 
                        num_heads_calculated = ch // num_head_channels
                        dim_head = num_head_channels
                    
                    layers.append(
                        AttentionBlock(
                            ch,
                            use_checkpoint=use_checkpoint,
                            num_heads=num_heads_calculated, 
                            num_head_channels=dim_head, 
                            use_new_attention_order=use_new_attention_order,
                        ) if not use_spatial_transformer else spatial_transformer_class(
                            ch,
                            num_heads_calculated,
                            dim_head,
                            depth=transformer_depth,
                            context_dim=context_dim,
                            use_context=ds in cross_attention_resolutions,
                            **spatial_transformer_kwargs,
                        )
                    )
                self.input_blocks.append(TimestepEmbedSequential(*layers))
                self._feature_size += ch
                input_block_chans.append(ch)
            if level != len(channel_mult) - 1:
                out_ch = ch
                self.input_blocks.append(
                    TimestepEmbedSequential(
                        ResBlock(
                            ch,
                            time_embed_dim,
                            dropout,
                            out_channels=out_ch,
                            dims=dims,
                            use_checkpoint=use_checkpoint,
                            use_scale_shift_norm=use_scale_shift_norm,
                            down=True,
                        )
                        if resblock_updown
                        else Downsample(
                            ch, conv_resample, dims=dims, out_channels=out_ch
                        )
                    )
                )
                ch = out_ch
                input_block_chans.append(ch)
                ds *= 2
                self._feature_size += ch

        if num_head_channels == -1: dim_head = ch // num_heads; num_heads_calculated = num_heads
        else: num_heads_calculated = ch // num_head_channels; dim_head = num_head_channels
        
        self.middle_block = TimestepEmbedSequential(
            ResBlock(
                ch, time_embed_dim, dropout, dims=dims, use_checkpoint=use_checkpoint,
                use_scale_shift_norm=use_scale_shift_norm,
            ),
            AttentionBlock(
                ch, use_checkpoint=use_checkpoint,
                num_heads=num_heads_calculated,
                num_head_channels=dim_head,
                use_new_attention_order=use_new_attention_order,
            ) if not use_spatial_transformer else spatial_transformer_class(
                ch, num_heads_calculated, dim_head,
                depth=transformer_depth, context_dim=context_dim,
                use_context=ds in cross_attention_resolutions, **spatial_transformer_kwargs,
            ),
            ResBlock(
                ch, time_embed_dim, dropout, dims=dims, use_checkpoint=use_checkpoint,
                use_scale_shift_norm=use_scale_shift_norm,
            ),
        )
        self._feature_size += ch

        self.output_blocks = nn.ModuleList([])
        for level, mult in list(enumerate(channel_mult))[::-1]:
            for i in range(num_res_blocks + 1):
                ich = input_block_chans.pop()
                layers = [
                    ResBlock(
                        ch + ich, time_embed_dim, dropout, out_channels=model_channels * mult,
                        dims=dims, use_checkpoint=use_checkpoint, use_scale_shift_norm=use_scale_shift_norm,
                    )
                ]
                ch = model_channels * mult
                if ds in attention_resolutions:
                    if num_head_channels == -1: dim_head = ch // num_heads_upsample 
                    else: num_heads_calculated = ch // num_head_channels; dim_head = num_head_channels

                    layers.append(
                        AttentionBlock(
                            ch, use_checkpoint=use_checkpoint,
                            num_heads=num_heads_calculated if num_head_channels !=-1 else num_heads_upsample,
                            num_head_channels=dim_head if num_head_channels !=-1 else -1,
                            use_new_attention_order=use_new_attention_order,
                        ) if not use_spatial_transformer else spatial_transformer_class(
                            ch, num_heads_calculated if num_head_channels !=-1 else num_heads_upsample, dim_head,
                            depth=transformer_depth, context_dim=context_dim,
                            use_context=ds in cross_attention_resolutions, **spatial_transformer_kwargs,
                        )
                    )
                if level and i == num_res_blocks:
                    out_ch = ch
                    layers.append(
                        ResBlock(
                            ch, time_embed_dim, dropout, out_channels=out_ch, dims=dims,
                            use_checkpoint=use_checkpoint, use_scale_shift_norm=use_scale_shift_norm, up=True,
                        ) if resblock_updown else Upsample(ch, conv_resample, dims=dims, out_channels=out_ch)
                    )
                    ds //= 2
                self.output_blocks.append(TimestepEmbedSequential(*layers))
                self._feature_size += ch

        self.out = nn.Sequential(
            normalization(ch),
            nn.SiLU(),
            zero_module(conv_nd(dims, model_channels, out_channels, 3, padding=1)),
        )
        if self.predict_codebook_ids:
            self.id_predictor = nn.Sequential(
                normalization(ch),
                conv_nd(dims, model_channels, n_embed, 1),
            )

    def convert_to_fp16(self):
        self.input_blocks.apply(convert_module_to_f16)
        self.middle_block.apply(convert_module_to_f16)
        self.output_blocks.apply(convert_module_to_f16)

    def convert_to_fp32(self):
        self.input_blocks.apply(convert_module_to_f32)
        self.middle_block.apply(convert_module_to_f32)
        self.output_blocks.apply(convert_module_to_f32)

    def forward(self, x, timesteps=None, context=None, y=None,
                is_ref: Optional[th.Tensor] = None, 
                external_kv_map: Optional[Dict[str, Dict[str, th.Tensor]]] = None,
                use_reference_exclusive_path_globally: Optional[th.Tensor] = None, 
                **kwargs): 
        assert (y is not None) == (
            self.num_classes is not None
        ), "must specify y if and only if the model is class-conditional"
        
        hs = []
        t_emb = timestep_embedding(timesteps, self.model_channels, repeat_only=False)
        
        # Default flags to False tensors if None, and ensure they are tensors
        if is_ref is None:
            is_ref = torch.tensor(False, device=x.device, dtype=torch.bool)
        elif not isinstance(is_ref, torch.Tensor):
            is_ref = torch.tensor(is_ref, device=x.device, dtype=torch.bool)

        if use_reference_exclusive_path_globally is None:
            use_reference_exclusive_path_globally = torch.tensor(False, device=x.device, dtype=torch.bool)
        elif not isinstance(use_reference_exclusive_path_globally, torch.Tensor):
            use_reference_exclusive_path_globally = torch.tensor(use_reference_exclusive_path_globally, device=x.device, dtype=torch.bool)

        emb = self.time_embed(t_emb)

        if self.num_classes is not None:
            assert y.shape[0] == x.shape[0] # Match batch size for y
            emb = emb + self.label_emb(y)

        if self.use_ref_emb and self.ref_emb is not None:
            # Compare is_ref tensor with a True tensor for conditional logic
            if is_ref == torch.tensor(True, device=is_ref.device, dtype=torch.bool):
                 emb = self.ref_emb.repeat(x.shape[0], 1) 
        
        h = x.type(self.dtype)
        
        for i_idx, module_block_seq in enumerate(self.input_blocks):
            current_block_name_prefix = f"input_blocks.{i_idx}"
            h = module_block_seq(h, emb, context,
                                 external_kv_map=external_kv_map,
                                 use_reference_exclusive_path_globally=use_reference_exclusive_path_globally,
                                 is_ref_pass_for_attention=is_ref, 
                                 module_block_name=current_block_name_prefix)
            hs.append(h)
        
        current_block_name_prefix = "middle_block"
        h = self.middle_block(h, emb, context,
                              external_kv_map=external_kv_map,
                              use_reference_exclusive_path_globally=use_reference_exclusive_path_globally,
                              is_ref_pass_for_attention=is_ref, 
                              module_block_name=current_block_name_prefix)
        
        for i_idx, module_block_seq in enumerate(self.output_blocks):
            h = th.cat([h, hs.pop()], dim=1)
            current_block_name_prefix = f"output_blocks.{i_idx}"
            h = module_block_seq(h, emb, context,
                                 external_kv_map=external_kv_map,
                                 use_reference_exclusive_path_globally=use_reference_exclusive_path_globally,
                                 is_ref_pass_for_attention=is_ref, 
                                 module_block_name=current_block_name_prefix)
            
        h = h.type(x.dtype)
        if self.predict_codebook_ids:
            return self.id_predictor(h)
        else:
            return self.out(h)


class EncoderUNetModel(nn.Module): 
    def __init__(
        self,
        image_size,
        in_channels,
        model_channels,
        out_channels,
        num_res_blocks,
        attention_resolutions,
        dropout=0,
        channel_mult=(1, 2, 4, 8),
        conv_resample=True,
        dims=2,
        use_checkpoint=False,
        use_fp16=False,
        num_heads=1,
        num_head_channels=-1,
        num_heads_upsample=-1,
        use_scale_shift_norm=False,
        resblock_updown=False,
        use_new_attention_order=False,
        pool="adaptive",
        *args,
        **kwargs
    ):
        super().__init__()

        if num_heads_upsample == -1:
            num_heads_upsample = num_heads

        self.in_channels = in_channels
        self.model_channels = model_channels
        self.out_channels = out_channels
        self.num_res_blocks = num_res_blocks
        self.attention_resolutions = attention_resolutions
        self.dropout = dropout
        self.channel_mult = channel_mult
        self.conv_resample = conv_resample
        self.use_checkpoint = use_checkpoint
        self.dtype = th.float16 if use_fp16 else th.float32
        self.num_heads = num_heads
        self.num_head_channels = num_head_channels
        self.num_heads_upsample = num_heads_upsample

        time_embed_dim = model_channels * 4
        self.time_embed = nn.Sequential(
            linear(model_channels, time_embed_dim),
            nn.SiLU(),
            linear(time_embed_dim, time_embed_dim),
        )

        self.input_blocks = nn.ModuleList(
            [
                TimestepEmbedSequential(
                    conv_nd(dims, in_channels, model_channels, 3, padding=1)
                )
            ]
        )
        self._feature_size = model_channels
        input_block_chans = [model_channels]
        ch = model_channels
        ds = 1
        for level, mult in enumerate(channel_mult):
            for _ in range(num_res_blocks):
                layers = [
                    ResBlock(
                        ch,
                        time_embed_dim,
                        dropout,
                        out_channels=mult * model_channels,
                        dims=dims,
                        use_checkpoint=use_checkpoint,
                        use_scale_shift_norm=use_scale_shift_norm,
                    )
                ]
                ch = mult * model_channels
                if ds in attention_resolutions:
                    # Determine num_heads and dim_head based on precedence (num_head_channels first)
                    if num_head_channels != -1:
                        num_heads_calculated = ch // num_head_channels
                        dim_head = num_head_channels
                    elif num_heads != -1:
                        num_heads_calculated = num_heads
                        dim_head = ch // num_heads
                    else: # Should not happen based on init checks
                        raise ValueError("Neither num_heads nor num_head_channels is validly set for attention block.")

                    layers.append(
                        AttentionBlock( 
                            ch,
                            use_checkpoint=use_checkpoint,
                            num_heads=num_heads_calculated,
                            num_head_channels=dim_head if num_head_channels !=-1 else -1, # Pass dim_head if derived from num_head_channels
                            use_new_attention_order=use_new_attention_order,
                        )
                    )
                self.input_blocks.append(TimestepEmbedSequential(*layers))
                self._feature_size += ch
                input_block_chans.append(ch)
            if level != len(channel_mult) - 1:
                out_ch = ch
                self.input_blocks.append(
                    TimestepEmbedSequential(
                        ResBlock(
                            ch,
                            time_embed_dim,
                            dropout,
                            out_channels=out_ch,
                            dims=dims,
                            use_checkpoint=use_checkpoint,
                            use_scale_shift_norm=use_scale_shift_norm,
                            down=True,
                        )
                        if resblock_updown
                        else Downsample(
                            ch, conv_resample, dims=dims, out_channels=out_ch
                        )
                    )
                )
                ch = out_ch
                input_block_chans.append(ch)
                ds *= 2
                self._feature_size += ch
        
        # Middle block attention head calculation
        if num_head_channels != -1:
            num_heads_calculated_middle = ch // num_head_channels
            dim_head_middle = num_head_channels
        elif num_heads != -1:
            num_heads_calculated_middle = num_heads
            dim_head_middle = ch // num_heads
        else:
            raise ValueError("Neither num_heads nor num_head_channels is validly set for middle attention block.")


        self.middle_block = TimestepEmbedSequential(
            ResBlock(
                ch,
                time_embed_dim,
                dropout,
                dims=dims,
                use_checkpoint=use_checkpoint,
                use_scale_shift_norm=use_scale_shift_norm,
            ),
            AttentionBlock( 
                ch,
                use_checkpoint=use_checkpoint,
                num_heads=num_heads_calculated_middle,
                num_head_channels=dim_head_middle if num_head_channels != -1 else -1,
                use_new_attention_order=use_new_attention_order,
            ),
            ResBlock(
                ch,
                time_embed_dim,
                dropout,
                dims=dims,
                use_checkpoint=use_checkpoint,
                use_scale_shift_norm=use_scale_shift_norm,
            ),
        )
        self._feature_size += ch
        self.pool = pool
        if pool == "adaptive":
            self.out = nn.Sequential(
                normalization(ch),
                nn.SiLU(),
                nn.AdaptiveAvgPool2d((1, 1)),
                zero_module(conv_nd(dims, ch, out_channels, 1)),
                nn.Flatten(),
            )
        elif pool == "attention":
            # For AttentionPool2d, num_heads_channels is a direct parameter.
            # Ensure num_head_channels is valid or derive appropriately.
            num_head_channels_for_pool = num_head_channels if num_head_channels !=-1 else (ch // num_heads if num_heads != -1 else 64) # Fallback for num_head_channels for pool
            if ch % num_head_channels_for_pool != 0: # Ensure divisibility
                 print(f"Warning: For AttentionPool2d, ch {ch} is not divisible by num_head_channels_for_pool {num_head_channels_for_pool}. Adjusting num_head_channels_for_pool to ch for single head.")
                 num_head_channels_for_pool = ch # Make it single head if not divisible

            self.out = nn.Sequential(
                normalization(ch),
                nn.SiLU(),
                AttentionPool2d(
                    (image_size // ds), ch, num_head_channels_for_pool, out_channels 
                ),
            )
        elif pool == "spatial":
            self.out = nn.Sequential(
                nn.Linear(self._feature_size, 2048),
                nn.ReLU(),
                nn.Linear(2048, self.out_channels),
            )
        elif pool == "spatial_v2":
            self.out = nn.Sequential(
                nn.Linear(self._feature_size, 2048),
                normalization(2048),
                nn.SiLU(),
                nn.Linear(2048, self.out_channels),
            )
        else:
            raise NotImplementedError(f"Unexpected {pool} pooling")

    def convert_to_fp16(self):
        self.input_blocks.apply(convert_module_to_f16)
        self.middle_block.apply(convert_module_to_f16)

    def convert_to_fp32(self):
        self.input_blocks.apply(convert_module_to_f32)
        self.middle_block.apply(convert_module_to_f32)

    def forward(self, x, timesteps):
        emb = self.time_embed(timestep_embedding(timesteps, self.model_channels))
        results = []
        h = x.type(self.dtype)
        for module in self.input_blocks:
            # EncoderUNetModel's TimestepEmbedSequential does not expect context, external_kv_map etc.
            h = module(h, emb) 
            if self.pool.startswith("spatial"):
                results.append(h.type(x.dtype).mean(dim=(2, 3)))
        h = self.middle_block(h, emb) 
        if self.pool.startswith("spatial"):
            results.append(h.type(x.dtype).mean(dim=(2, 3)))
            h = th.cat(results, axis=-1)
            return self.out(h)
        else:
            h = h.type(x.dtype)
            return self.out(h)