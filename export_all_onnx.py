import argparse
from contextlib import nullcontext
import math
import os
from pathlib import Path
import random
import traceback 

import torch
import torch.nn.functional as F
from ldm.modules.diffusionmodules.openaimodel import AttentionBlock, QKVAttentionLegacy
from ldm.modules.diffusionmodules.util import GroupNorm32
from omegaconf import OmegaConf
from PIL import Image
import numpy as np
from typing import Optional # Added Optional

from ldm.util import instantiate_from_config
from ldm.models.diffusion.ddpm import LatentDiffusion #, DiffusionWrapper
from ldm.models.autoencoder import VQModelInterface
import ldm.cache_kv as cache_kv_module
from onnx_postprocess import finalize_onnx_model

import onnx
from onnx import numpy_helper
from onnx import helper, checker # Ensure checker is imported

# --- Helper Functions (remains the same) ---
# ...
def read_and_normalize_image_onnx(image_pil, resize=(512, 512)):
    image = image_pil.convert("RGB")
    if image.size != resize:
        image = image.resize(resize, Image.Resampling.LANCZOS)

    img_np = np.array(image)
    img_np = img_np.astype(np.float32)
    img_tensor = torch.from_numpy(img_np).permute(2, 0, 1)

    image_tensor_norm = img_tensor / 127.5 - 1.0
    return image_tensor_norm.unsqueeze(0)

class VAEEncoderONNXWrapper(torch.nn.Module):
    def __init__(self, first_stage_model: VQModelInterface):
        super().__init__()
        self.encoder = first_stage_model.encoder
        self.quant_conv = first_stage_model.quant_conv

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.encoder(x)
        h = self.quant_conv(h)
        return h

class VAEDecoderONNXWrapper(torch.nn.Module):
    def __init__(
        self,
        first_stage_model: VQModelInterface,
        scale_factor: float,
        include_vq_quantize: bool = False,
    ):
        super().__init__()
        self.first_stage_model = first_stage_model
        self.include_vq_quantize = bool(include_vq_quantize)
        if isinstance(scale_factor, torch.Tensor):
            self.scale_factor = scale_factor.float().item() if scale_factor.numel() == 1 else scale_factor.float()
        else:
            self.scale_factor = float(scale_factor)

    def forward(self, scaled_latent: torch.Tensor) -> torch.Tensor:
        if isinstance(self.scale_factor, float) and self.scale_factor == 1.0:
            z_unscaled = scaled_latent
        else:
            z_unscaled = scaled_latent / self.scale_factor
        if self.include_vq_quantize:
            z_unscaled, _, _ = self.first_stage_model.quantize(z_unscaled)
        quant_after_post_quant_conv = self.first_stage_model.post_quant_conv(z_unscaled)
        reconstruction = self.first_stage_model.decoder(quant_after_post_quant_conv)
        return reconstruction


class UNetONNXWrapperCleanExternalKV(torch.nn.Module):
    """Clean external-KV UNet wrapper without unused bool flag inputs."""

    def __init__(self, unet_model: torch.nn.Module, qkv_layers_info_sorted: list):
        super().__init__()
        self.unet_model = unet_model
        self.qkv_layer_names_sorted = [info[0] for info in qkv_layers_info_sorted]

    def forward(
        self,
        x_unet_input: torch.Tensor,
        timesteps: torch.Tensor,
        *kv_inputs_tuple: torch.Tensor,
    ) -> torch.Tensor:
        external_kv_map_for_unet = {}
        for i, layer_name in enumerate(self.qkv_layer_names_sorted):
            if i * 2 + 1 < len(kv_inputs_tuple):
                external_kv_map_for_unet[layer_name] = {
                    "k": kv_inputs_tuple[i * 2],
                    "v": kv_inputs_tuple[i * 2 + 1],
                }
        return self.unet_model(
            x_unet_input,
            timesteps,
            context=None,
            y=None,
            is_ref=False,
            external_kv_map=external_kv_map_for_unet,
            use_reference_exclusive_path_globally=False,
        )

class UNetONNXWrapperWithExternalKV(torch.nn.Module):
    def __init__(self, unet_model: torch.nn.Module, qkv_layers_info_sorted: list):
        super().__init__()
        self.unet_model = unet_model
        # qkv_layers_info_sorted is a list of tuples: (name, num_heads, ch_per_head)
        self.qkv_layer_names_sorted = [info[0] for info in qkv_layers_info_sorted]

    def forward(self, 
                x_unet_input: torch.Tensor, 
                timesteps: torch.Tensor, 
                context: Optional[torch.Tensor],
                y: Optional[torch.Tensor],
                is_ref_flag_input: torch.Tensor, 
                use_reference_exclusive_path_globally_input: torch.Tensor, 
                *kv_inputs_tuple: torch.Tensor):

        external_kv_map_for_unet = {}
        expected_kv_count = len(self.qkv_layer_names_sorted) * 2
        if len(kv_inputs_tuple) != expected_kv_count:
            # This check is for runtime, not ONNX export time if shapes are symbolic.
            # For export, the number of dummy inputs must match.
            pass # raise ValueError(f"UNetONNXWrapperWithExternalKV: Expected {expected_kv_count} K/V inputs, got {len(kv_inputs_tuple)}")

        for i, layer_name in enumerate(self.qkv_layer_names_sorted):
            # Ensure enough inputs are provided in kv_inputs_tuple
            if i * 2 + 1 < len(kv_inputs_tuple):
                k_tensor = kv_inputs_tuple[i * 2]
                v_tensor = kv_inputs_tuple[i * 2 + 1]
                external_kv_map_for_unet[layer_name] = {'k': k_tensor, 'v': v_tensor}
            # else:
                # This case should not be hit if dummy inputs correctly match qkv_layer_names_sorted
                # print(f"Warning: Not enough K/V inputs in tuple for layer {layer_name}")


        return self.unet_model(x_unet_input, timesteps, context=context, y=y,
                               is_ref=is_ref_flag_input,
                               external_kv_map=external_kv_map_for_unet,
                               use_reference_exclusive_path_globally=use_reference_exclusive_path_globally_input)

# --- ONNX Verification Function ---
def verify_baked_kv_in_onnx(
    onnx_unet_path: str, 
    expected_num_refs: int, 
    pytorch_unet_model_after_baking: torch.nn.Module # Pass the model *after* bake_kv was called
):
    print(f"\n--- Verifying baked K/V in UNet ONNX: {onnx_unet_path} ---")
    if not Path(onnx_unet_path).exists():
        print(f"ERROR: ONNX file not found at {onnx_unet_path}")
        return False

    try:
        onnx_model = onnx.load(onnx_unet_path)
        onnx.checker.check_model(onnx_model)
    except Exception as e:
        print(f"ERROR: Could not load or check ONNX model: {e}")
        return False

    initializers = {init.name: init for init in onnx_model.graph.initializer}
    
    qkv_legacy_modules_pytorch = []
    for name, module in pytorch_unet_model_after_baking.named_modules():
        if isinstance(module, QKVAttentionLegacy):
            qkv_legacy_modules_pytorch.append((name, module))
            
    if not qkv_legacy_modules_pytorch:
        print("WARNING: No QKVAttentionLegacy modules found in the PyTorch UNet model to verify against.")
        return True

    print(f"Found {len(qkv_legacy_modules_pytorch)} QKVAttentionLegacy modules in PyTorch UNet.")
    
    verified_layers_count = 0
    mismatched_value_layers_count = 0
    pytorch_baked_layers_count = 0

    for pt_name, pt_module in qkv_legacy_modules_pytorch:
        has_baked_k_pytorch = hasattr(pt_module, 'baked_k') and pt_module.baked_k is not None
        has_baked_v_pytorch = hasattr(pt_module, 'baked_v') and pt_module.baked_v is not None

        if has_baked_k_pytorch and has_baked_v_pytorch:
            pytorch_baked_layers_count += 1
            
            possible_onnx_k_names = [
                pt_name + ".baked_k",
                pt_name.replace('.', '_') + "_baked_k"
            ]
            possible_onnx_v_names = [
                pt_name + ".baked_v",
                pt_name.replace('.', '_') + "_baked_v"
            ]
            
            onnx_k_tensor_np = None
            onnx_v_tensor_np = None
            found_onnx_k_name = None
            found_onnx_v_name = None

            for name_candidate in possible_onnx_k_names:
                if name_candidate in initializers:
                    onnx_k_tensor_np = numpy_helper.to_array(initializers[name_candidate])
                    found_onnx_k_name = name_candidate
                    break
            
            for name_candidate in possible_onnx_v_names:
                if name_candidate in initializers:
                    onnx_v_tensor_np = numpy_helper.to_array(initializers[name_candidate])
                    found_onnx_v_name = name_candidate
                    break

            if onnx_k_tensor_np is not None and onnx_v_tensor_np is not None:
                pt_baked_k_np = pt_module.baked_k.clone().cpu().numpy()
                pt_baked_v_np = pt_module.baked_v.clone().cpu().numpy()

                k_match = np.allclose(pt_baked_k_np, onnx_k_tensor_np, atol=1e-5)
                v_match = np.allclose(pt_baked_v_np, onnx_v_tensor_np, atol=1e-5)

                if k_match and v_match:
                    verified_layers_count += 1
                else:
                    mismatched_value_layers_count += 1
                    print(f"  WARNING: Value mismatch for PyTorch layer '{pt_name}'.")
                    if not k_match: print(f"    Baked_k differs. PyTorch sum: {pt_baked_k_np.sum()}, ONNX sum: {onnx_k_tensor_np.sum()}")
                    if not v_match: print(f"    Baked_v differs. PyTorch sum: {pt_baked_v_np.sum()}, ONNX sum: {onnx_v_tensor_np.sum()}")
            elif expected_num_refs > 0 : 
                print(f"  WARNING: PyTorch layer '{pt_name}' has baked K/V, but corresponding initializers not found in ONNX with common names.")
                mismatched_value_layers_count += 1


    print(f"Total QKVAttentionLegacy layers in PyTorch model: {len(qkv_legacy_modules_pytorch)}")
    print(f"Number of these layers with baked K/V in PyTorch model: {pytorch_baked_layers_count}")
    
    if expected_num_refs > 0:
        if pytorch_baked_layers_count == 0:
            print("ERROR: No layers in the PyTorch model seem to have K/V baked, even though refs were provided.")
            return False
        if verified_layers_count > 0 and mismatched_value_layers_count == 0:
            print(f"SUCCESS: Verified baked K/V values for {verified_layers_count}/{pytorch_baked_layers_count} applicable PyTorch layers against ONNX initializers.")
            if verified_layers_count < pytorch_baked_layers_count:
                 print(f"WARNING: Could not find/match ONNX initializers for {pytorch_baked_layers_count - verified_layers_count} PyTorch layers that had baked K/V. Naming convention might differ.")
            return True
        elif mismatched_value_layers_count > 0:
            print(f"ERROR: Value mismatches found for {mismatched_value_layers_count} layer(s). Baked K/V might not be correctly transferred.")
            return False
        else: 
            print("ERROR: No ONNX initializers could be matched by name for PyTorch layers that have baked K/V. Check ONNX naming.")
            return False
            
    else: # expected_num_refs == 0
        if pytorch_baked_layers_count > 0:
            print(f"ERROR: {pytorch_baked_layers_count} PyTorch layers have baked K/V, but none were expected (num_refs_for_export was 0 or export mode was not bake_kv).")
            return False
        onnx_initializers_with_baked_k = [name for name in initializers if name.endswith(".baked_k") or "_baked_k" in name]
        onnx_initializers_with_baked_v = [name for name in initializers if name.endswith(".baked_v") or "_baked_v" in name]
        if len(onnx_initializers_with_baked_k) > 0 or len(onnx_initializers_with_baked_v) > 0:
            print(f"ERROR: Found {len(onnx_initializers_with_baked_k)} baked_k and {len(onnx_initializers_with_baked_v)} baked_v initializers in ONNX, but none were expected.")
            return False
        print("SUCCESS: No K/V baked into PyTorch model and no unexpected baked_k/v initializers found in ONNX, as expected.")
        return True

def verify_external_kv_inputs_in_onnx(onnx_unet_path: str, expected_qkv_layers_info: list, expect_exclusive_path_input: bool):
    print(f"\n--- Verifying external K/V inputs in UNet ONNX: {onnx_unet_path} ---")
    if not Path(onnx_unet_path).exists():
        print(f"ERROR: ONNX file not found at {onnx_unet_path}")
        return False
    try:
        onnx_model = onnx.load(onnx_unet_path)
        onnx.checker.check_model(onnx_model)
    except Exception as e:
        print(f"ERROR: Could not load or check ONNX model: {e}")
        return False

    graph_input_names = {inp.name for inp in onnx_model.graph.input}
    all_expected_inputs_found = True

    if expect_exclusive_path_input:
        if "use_reference_exclusive_path_globally_input" not in graph_input_names:
            print("ERROR: Expected ONNX input 'use_reference_exclusive_path_globally_input' not found.")
            all_expected_inputs_found = False
        else:
            print("SUCCESS: ONNX input 'use_reference_exclusive_path_globally_input' was found.")


    for layer_info in expected_qkv_layers_info:
        layer_name = layer_info[0]
        k_input_name = f"{layer_name.replace('.', '_')}_k_ext"
        v_input_name = f"{layer_name.replace('.', '_')}_v_ext"
        if k_input_name not in graph_input_names: print(f"ERROR: Expected K input '{k_input_name}' not found in ONNX graph."); all_expected_inputs_found = False
        if v_input_name not in graph_input_names: print(f"ERROR: Expected V input '{v_input_name}' not found in ONNX graph."); all_expected_inputs_found = False

    if all_expected_inputs_found: print(f"SUCCESS: All {len(expected_qkv_layers_info)*2} K/V inputs (and exclusive path flag if expected) found in ONNX graph.")
    else: print("ERROR: Some expected external K/V inputs were missing from the ONNX graph.")
    return all_expected_inputs_found

# --- Main Export Function ---
def export_all_ref_ldm_to_onnx(args: argparse.Namespace):
    # ... (model loading as before) ...
    print("Loading ReF-LDM model configuration...")
    model_config_full = OmegaConf.load(args.model_config_path)
    model_config_full.model.params.first_stage_config.params.ckpt_path = args.vae_ckpt_path
    keys_to_pop_from_ldm_params = [
        'ckpt_path', 'perceptual_loss_config', 'val_loss_run_ddim_steps',
        'val_loss_run_ddim_cfg_scale', 'val_loss_run_ddim_cfg_key', 'scheduler_config'
    ]
    for k_to_pop in keys_to_pop_from_ldm_params:
        model_config_full.model.params.pop(k_to_pop, None)
    print("Instantiating full ReF-LDM model...")
    model: LatentDiffusion = instantiate_from_config(model_config_full.model)
    print(f"Loading ReF-LDM UNet (and scale_factor) weights from: {args.model_ckpt_path}")
    ldm_state_dict = torch.load(args.model_ckpt_path, map_location='cpu', weights_only=False)
    if 'state_dict' in ldm_state_dict: ldm_state_dict = ldm_state_dict['state_dict']
    expected_ldm_keys = set(model.state_dict().keys())
    filtered_ldm_state_dict = {
        k: v for k, v in ldm_state_dict.items()
        if k in expected_ldm_keys and not k.startswith("first_stage_model.")
    }
    missing, unexpected = model.load_state_dict(filtered_ldm_state_dict, strict=False)
    print(f"ReF-LDM UNet weights loaded. Missing: {len(missing)}, Unexpected: {len(unexpected)}")
    if missing: print(f"INFO: Missing LDM/UNet keys: {str(missing[:5])[:100]}...")
    if unexpected: print(f"INFO: Ignored LDM/UNet keys: {str(unexpected[:5])[:100]}...")
    model.eval()
    model = model.cpu()

    use_ema = getattr(args, "use_ema", True)
    ema_ctx = (
        model.ema_scope("ONNX Export")
        if (use_ema and getattr(model, "use_ema", False))
        else nullcontext()
    )
    export_opset = min(int(args.opset_version), 20)
    fuse_groupnorm = bool(getattr(args, "fuse_groupnorm", True)) and int(args.opset_version) >= 21
    static_spatial = bool(getattr(args, "static_spatial", True))

    unet_model_to_export_and_verify = model.model.diffusion_model

    vae: VQModelInterface = model.first_stage_model
    scale_factor_val = model.scale_factor
    print(f"Using VAE from first_stage_model and scale_factor: {scale_factor_val}")
    print(
        f"Export settings: use_ema={use_ema}, opset={args.opset_version} "
        f"(torch_export={export_opset}, fuse_groupnorm={fuse_groupnorm}), "
        f"static_spatial={static_spatial}, "
        f"include_vq_quantize={getattr(args, 'include_vq_quantize', False)}, "
        f"drop_unused_flag_inputs={getattr(args, 'drop_unused_flag_inputs', True)}"
    )
    
    print("\n--- Exporting VAE Encoder ---")
    image_h_orig = model_config_full.model.params.first_stage_config.params.ddconfig.resolution
    image_w_orig = image_h_orig
    dummy_image_input_encoder = read_and_normalize_image_onnx(
        Image.new("RGB", (image_w_orig, image_h_orig), color="blue"),
        resize=(image_w_orig, image_h_orig)
    ).cpu()
    vae_encoder_wrapper = VAEEncoderONNXWrapper(vae).eval().cpu()
    output_encoder_path = Path(args.output_path_vae_encoder)
    output_encoder_path.parent.mkdir(parents=True, exist_ok=True)
    if static_spatial and not args.dynamic_batch:
        dynamic_axes_encoder = None
    elif static_spatial and args.dynamic_batch:
        dynamic_axes_encoder = {
            'image_input': {0: 'batch_size'},
            'latent_pre_quant_unscaled': {0: 'batch_size'},
        }
    elif args.dynamic_batch:
        dynamic_axes_encoder = {
            'image_input': {0: 'batch_size', 2: 'height', 3: 'width'},
            'latent_pre_quant_unscaled': {0: 'batch_size', 2: 'latent_height', 3: 'latent_width'},
        }
    else:
        dynamic_axes_encoder = {
            'image_input': {2: 'height', 3: 'width'},
            'latent_pre_quant_unscaled': {2: 'latent_height', 3: 'latent_width'},
        }
    if not output_encoder_path.exists() or args.overwrite_existing:
        try:
            torch.onnx.export(
                vae_encoder_wrapper,
                dummy_image_input_encoder,
                str(output_encoder_path),
                export_params=True,
                opset_version=export_opset,
                do_constant_folding=True,
                input_names=['image_input'],
                output_names=['latent_pre_quant_unscaled'],
                dynamic_axes=dynamic_axes_encoder,
                dynamo=False,
            )
            stats = finalize_onnx_model(str(output_encoder_path), fuse_groupnorm=fuse_groupnorm)
            print(f"VAE Encoder ONNX export successful: {output_encoder_path} ({stats})")
        except Exception as e: print(f"VAE Encoder ONNX export FAILED: {e}"); traceback.print_exc()
    else: print(f"VAE Encoder ONNX already exists (skipping): {output_encoder_path}")

    print("\n--- Exporting VAE Decoder ---")
    latent_H_for_unet, latent_W_for_unet = args.image_size // 8, args.image_size // 8
    vae_z_channels = model_config_full.model.params.first_stage_config.params.ddconfig.z_channels
    dummy_scaled_latent_input_decoder = torch.randn(1, vae_z_channels, latent_H_for_unet, latent_W_for_unet).cpu()
    vae_decoder_wrapper = VAEDecoderONNXWrapper(
        vae,
        scale_factor_val,
        include_vq_quantize=getattr(args, "include_vq_quantize", False),
    ).eval().cpu()
    output_decoder_path = Path(args.output_path_vae_decoder)
    output_decoder_path.parent.mkdir(parents=True, exist_ok=True)
    if static_spatial and not args.dynamic_batch:
        dynamic_axes_decoder = None
    elif static_spatial and args.dynamic_batch:
        dynamic_axes_decoder = {
            'scaled_latent_input': {0: 'batch_size'},
            'image_output': {0: 'batch_size'},
        }
    elif args.dynamic_batch:
        dynamic_axes_decoder = {
            'scaled_latent_input': {0: 'batch_size', 2: 'latent_height', 3: 'latent_width'},
            'image_output': {0: 'batch_size', 2: 'output_height', 3: 'output_width'},
        }
    else:
        dynamic_axes_decoder = {
            'scaled_latent_input': {2: 'latent_height', 3: 'latent_width'},
            'image_output': {2: 'output_height', 3: 'output_width'},
        }
    if not output_decoder_path.exists() or args.overwrite_existing:
        try:
            torch.onnx.export(
                vae_decoder_wrapper,
                dummy_scaled_latent_input_decoder,
                str(output_decoder_path),
                export_params=True,
                opset_version=export_opset,
                do_constant_folding=True,
                input_names=['scaled_latent_input'],
                output_names=['image_output'],
                dynamic_axes=dynamic_axes_decoder,
                dynamo=False,
            )
            stats = finalize_onnx_model(str(output_decoder_path), fuse_groupnorm=fuse_groupnorm)
            print(f"VAE Decoder ONNX export successful: {output_decoder_path} ({stats})")
        except Exception as e: print(f"VAE Decoder ONNX export FAILED: {e}"); traceback.print_exc()
    else: print(f"VAE Decoder ONNX already exists (skipping): {output_decoder_path}")

# --- UNet Export ---
    print("\n--- Exporting UNet ---")
    unet_in_channels = unet_model_to_export_and_verify.in_channels
    unet_out_channels = unet_model_to_export_and_verify.out_channels
    
    dummy_lq_pil = Image.new("RGB", (args.image_size, args.image_size), color="gray")
    dummy_lq_norm = read_and_normalize_image_onnx(dummy_lq_pil, resize=(args.image_size, args.image_size)).cpu()
    
    dummy_timesteps = torch.randint(0, model.num_timesteps, (1,), device='cpu').long()
    dummy_noisy_latent = torch.randn(1, unet_out_channels, latent_H_for_unet, latent_W_for_unet, device='cpu')

    with torch.no_grad():
        lq_latent_encoded_unscaled = model.encode_first_stage(dummy_lq_norm)
        lq_latent_scaled = model.get_first_stage_encoding(lq_latent_encoded_unscaled).cpu()
    
    expected_lq_latent_channels = unet_in_channels - unet_out_channels
    if lq_latent_scaled.shape[1] != expected_lq_latent_channels:
        if expected_lq_latent_channels == 0: 
            lq_latent_scaled = torch.empty(1, 0, latent_H_for_unet, latent_W_for_unet, device='cpu')
        elif expected_lq_latent_channels > 0: 
            lq_latent_scaled = torch.zeros(1, expected_lq_latent_channels, latent_H_for_unet, latent_W_for_unet, device='cpu')
        else: 
            raise ValueError(f"Cannot handle expected_lq_latent_channels = {expected_lq_latent_channels}")
            
    x_unet_input = torch.cat([dummy_noisy_latent, lq_latent_scaled], dim=1)
    if x_unet_input.shape[1] != unet_in_channels:
        raise ValueError(f"Final UNet input channel mismatch. Expected {unet_in_channels}, got {x_unet_input.shape[1]}")

    num_refs_for_verification = 0
    do_constant_folding_unet = True # Default

    if args.export_mode == "bake_kv":
        print("Export mode: bake_kv")
        if args.num_refs_for_export <= 0:
            print("Warning: bake_kv mode selected but num_refs_for_export is 0. No K/V will be baked.")
            for name_m, module_m in unet_model_to_export_and_verify.named_modules(): 
                if isinstance(module_m, QKVAttentionLegacy): module_m.bake_kv([], [])
            if hasattr(cache_kv_module, 'clear_cache'): cache_kv_module.clear_cache()
            if hasattr(cache_kv_module, 'mode'): cache_kv_module.mode = None
            num_refs_for_verification = 0
        elif not model.model.diffusion_model.use_ref_emb :
             print("Warning: bake_kv mode selected but UNet's use_ref_emb is False. K/V baking might not behave as expected for reference features.")
        else:
            print(f"Pre-populating K,V cache with {args.num_refs_for_export} real reference image(s) for baking...")
            if not args.ref_images_folder or not Path(args.ref_images_folder).is_dir():
                raise ValueError("--ref_images_folder must be a valid directory when num_refs_for_export > 0 for bake_kv mode.")
            ref_folder = Path(args.ref_images_folder)
            image_extensions = ['*.png', '*.jpg', '*.jpeg', '*.bmp', '*.PNG', '*.JPG', '*.JPEG', '*.BMP']
            all_ref_paths = []
            for ext_glob in image_extensions: all_ref_paths.extend(list(ref_folder.glob(ext_glob)))
            
            if len(all_ref_paths) < args.num_refs_for_export:
                raise ValueError(f"Not enough images in {ref_folder} ({len(all_ref_paths)}) to satisfy num_refs_for_export={args.num_refs_for_export}.")
            
            selected_ref_paths = random.sample(all_ref_paths, args.num_refs_for_export)
            print(f"Selected reference images for UNet K/V baking: {[p.name for p in selected_ref_paths]}")
            
            real_refs_norm_list_bake = []
            for ref_path_bake in selected_ref_paths:
                ref_pil_bake = Image.open(ref_path_bake)
                real_refs_norm_list_bake.append(read_and_normalize_image_onnx(ref_pil_bake, resize=(args.image_size, args.image_size)).cpu())

            cache_kv_module.mode = 'save'
            cache_kv_module.clear_cache()
            dummy_timesteps_for_ref_bake = torch.zeros(1, device='cpu').long()

            for i_ref_bake, ref_norm_single_bake in enumerate(real_refs_norm_list_bake):
                with torch.no_grad():
                    c_ref_latent_unscaled_bake = model.encode_first_stage(ref_norm_single_bake)
                
                ref_latent_for_unet_bake = c_ref_latent_unscaled_bake
                pad_channels_bake = unet_model_to_export_and_verify.in_channels - ref_latent_for_unet_bake.shape[1]
                if pad_channels_bake < 0: 
                    raise ValueError(f"Ref latent channel {ref_latent_for_unet_bake.shape[1]} > UNet input {unet_model_to_export_and_verify.in_channels}")
                elif pad_channels_bake > 0:
                    ref_latent_for_unet_bake = F.pad(ref_latent_for_unet_bake, (0,0,0,0,0,pad_channels_bake), mode='constant', value=0)
                
                with torch.no_grad():
                    is_ref_tensor_true = torch.tensor(True, device='cpu', dtype=torch.bool)
                    _ = unet_model_to_export_and_verify(ref_latent_for_unet_bake, dummy_timesteps_for_ref_bake, context=None, is_ref=is_ref_tensor_true)
            
            print("Baking K,V cache into UNet attention layers for ONNX export...")
            AVERAGE_BAKED_REFS = args.average_refs_for_baking 
            print(f"INFO: Using REFERENCE_KV_SCALE_FACTOR: {args.reference_kv_scale_factor}, AVERAGE_BAKED_REFS: {AVERAGE_BAKED_REFS}")

            for name, module in unet_model_to_export_and_verify.named_modules():
                if isinstance(module, QKVAttentionLegacy):
                    k_list_for_layer = cache_kv_module.k.get(id(module), [])
                    v_list_for_layer = cache_kv_module.v.get(id(module), [])
                    if k_list_for_layer and v_list_for_layer:
                        if AVERAGE_BAKED_REFS and len(k_list_for_layer) > 1:
                            stacked_k = torch.stack(k_list_for_layer, dim=0)
                            final_k_for_baking = torch.mean(stacked_k, dim=0) * args.reference_kv_scale_factor
                            stacked_v = torch.stack(v_list_for_layer, dim=0)
                            final_v_for_baking = torch.mean(stacked_v, dim=0) * args.reference_kv_scale_factor
                            module.bake_kv([final_k_for_baking.detach().clone()], [final_v_for_baking.detach().clone()])
                        else: 
                            scaled_k_list = [k.clone().detach() * args.reference_kv_scale_factor for k in k_list_for_layer]
                            scaled_v_list = [v.clone().detach() * args.reference_kv_scale_factor for v in v_list_for_layer]
                            module.bake_kv(scaled_k_list, scaled_v_list) 
                    else:
                        module.bake_kv([], []) 
            print("Finished baking K,V into UNet.")
            cache_kv_module.clear_cache()
            cache_kv_module.mode = None
            num_refs_for_verification = args.num_refs_for_export
    
    elif args.export_mode == "base_unet_no_kv": # Renamed for clarity
        print("Export mode: base_unet_no_kv. Exporting BASE UNet (no K/V baked).")
        print("Ensuring no stale baked K/V in the PyTorch model instance...")
        for name, module in unet_model_to_export_and_verify.named_modules():
            if isinstance(module, QKVAttentionLegacy):
                module.bake_kv([], []) 
        if hasattr(cache_kv_module, 'clear_cache'): cache_kv_module.clear_cache()
        if hasattr(cache_kv_module, 'mode'): cache_kv_module.mode = None
        num_refs_for_verification = 0 
    
    elif args.export_mode == "unet_with_external_kv_inputs":
        print("Export mode: unet_with_external_kv_inputs. Exporting UNet with explicit K/V tensor inputs.")
        do_constant_folding_unet = True
        drop_unused_flag_inputs = bool(getattr(args, "drop_unused_flag_inputs", True))
        use_4d_attention = not bool(getattr(args, "legacy_3d_attention", False))
        strip_gn_casts = not bool(getattr(args, "keep_gn_casts", False))
        print("Ensuring no stale baked K/V in the PyTorch model instance...")
        for name, module in unet_model_to_export_and_verify.named_modules():
            if isinstance(module, QKVAttentionLegacy):
                module.bake_kv([], [])
        if hasattr(cache_kv_module, 'clear_cache'): cache_kv_module.clear_cache()
        if hasattr(cache_kv_module, 'mode'): cache_kv_module.mode = None

        print("Determining K/V shapes for ONNX graph inputs by a dummy reference pass...")
        qkv_layers_info_for_onnx = []
        dummy_ref_pil = Image.new("RGB", (args.image_size, args.image_size), color="cyan")
        dummy_ref_norm = read_and_normalize_image_onnx(dummy_ref_pil, resize=(args.image_size, args.image_size)).cpu()
        dummy_timesteps_for_ref_shape = torch.zeros(1, device='cpu').long()

        cache_kv_module.mode = 'save'
        cache_kv_module.clear_cache()
        with torch.no_grad():
            c_ref_latent_unscaled_shape = model.encode_first_stage(dummy_ref_norm)
            ref_latent_for_unet_shape = c_ref_latent_unscaled_shape
            pad_channels_shape = unet_model_to_export_and_verify.in_channels - ref_latent_for_unet_shape.shape[1]
            if pad_channels_shape < 0: raise ValueError("Ref latent channel > UNet input for shape finding")
            elif pad_channels_shape > 0: ref_latent_for_unet_shape = F.pad(ref_latent_for_unet_shape, (0,0,0,0,0,pad_channels_shape))
            
            is_ref_tensor_true_shape = torch.tensor(True, device='cpu', dtype=torch.bool)
            _ = unet_model_to_export_and_verify(ref_latent_for_unet_shape, dummy_timesteps_for_ref_shape, context=None, is_ref=is_ref_tensor_true_shape)

        for pt_name, pt_module in unet_model_to_export_and_verify.named_modules():
            if isinstance(pt_module, QKVAttentionLegacy):
                if id(pt_module) in cache_kv_module.k and cache_kv_module.k[id(pt_module)]:
                    k_sample = cache_kv_module.k[id(pt_module)][0]
                    num_h, ch_p_h, seq_len_single = k_sample.shape
                    qkv_layers_info_for_onnx.append((pt_name, int(num_h), int(ch_p_h), int(seq_len_single)))
                else:
                    print(f"Warning: QKVAttentionLegacy layer '{pt_name}' did not cache K tensor during dummy ref pass. Cannot determine shape for ONNX input.")

        qkv_layers_info_for_onnx.sort(key=lambda x: x[0])
        cache_kv_module.clear_cache()
        cache_kv_module.mode = None

        if not qkv_layers_info_for_onnx:
            raise RuntimeError("No QKVAttentionLegacy layers found or no K/V shapes determined. Cannot export in 'unet_with_external_kv_inputs' mode.")
        print(f"Found {len(qkv_layers_info_for_onnx)} QKVAttentionLegacy layers for external K/V inputs.")

        unet_uses_context = False
        if getattr(unet_model_to_export_and_verify, 'context_dim', None) is not None:
            for module_unet in unet_model_to_export_and_verify.modules():
                if type(module_unet).__name__ == 'SpatialTransformer':
                    unet_uses_context = True
                    break

        dummy_context_tensor = torch.randn(1, 1, 1, device='cpu') if unet_uses_context else None
        dummy_y_tensor = torch.zeros(1, dtype=torch.long, device='cpu') if unet_model_to_export_and_verify.num_classes is not None else None

        dummy_trace_batch_size = 1
        dummy_kv_inputs_for_trace = []
        for _, num_h, ch_p_h, seq_len_single in qkv_layers_info_for_onnx:
            dummy_k = torch.randn(dummy_trace_batch_size, num_h, ch_p_h, seq_len_single, device='cpu')
            dummy_v = torch.randn(dummy_trace_batch_size, num_h, ch_p_h, seq_len_single, device='cpu')
            dummy_kv_inputs_for_trace.extend([dummy_k, dummy_v])

        if drop_unused_flag_inputs and dummy_context_tensor is None and dummy_y_tensor is None:
            unet_onnx_wrapper = UNetONNXWrapperCleanExternalKV(
                unet_model_to_export_and_verify, qkv_layers_info_for_onnx
            )
            active_onnx_input_names_std_list = ['x_noisy_plus_lq_latent', 'timesteps']
            unet_args_for_export_trace = tuple([x_unet_input, dummy_timesteps] + dummy_kv_inputs_for_trace)
        else:
            unet_onnx_wrapper = UNetONNXWrapperWithExternalKV(
                unet_model_to_export_and_verify, qkv_layers_info_for_onnx
            )
            dummy_is_ref_tensor = torch.tensor([False], dtype=torch.bool)
            dummy_exclusive_path_tensor = torch.tensor([False], dtype=torch.bool)
            _wrapper_std_inputs_ordered = [
                ('x_noisy_plus_lq_latent', x_unet_input),
                ('timesteps', dummy_timesteps),
                ('context_placeholder', dummy_context_tensor),
                ('class_labels_placeholder', dummy_y_tensor),
                ('is_ref_flag_input', dummy_is_ref_tensor),
                ('use_reference_exclusive_path_globally_input', dummy_exclusive_path_tensor),
            ]
            active_onnx_input_names_std_list = [name for name, val in _wrapper_std_inputs_ordered if val is not None]
            unet_args_for_export_trace = tuple(
                [val for _, val in _wrapper_std_inputs_ordered] + dummy_kv_inputs_for_trace
            )

        kv_name_start_idx = len(active_onnx_input_names_std_list)
        onnx_input_names_trace = list(active_onnx_input_names_std_list)
        for layer_name_str, _, _, _ in qkv_layers_info_for_onnx:
            clean_name = layer_name_str.replace('.', '_')
            onnx_input_names_trace.extend([f"{clean_name}_k_ext", f"{clean_name}_v_ext"])

        model_to_export_final = unet_onnx_wrapper
    else: 
        # This branch is for "bake_kv" or "base_unet_no_kv"
        drop_unused_flag_inputs = False
        use_4d_attention = False
        strip_gn_casts = not bool(getattr(args, "keep_gn_casts", False))
        qkv_layers_info_for_onnx = []
        kv_name_start_idx = 0
        unet_uses_context = False
        model_to_export_final = unet_model_to_export_and_verify

        if unet_uses_context:
            dummy_context_tensor_base = torch.randn(1, 1, 1, device='cpu')
        else:
            dummy_context_tensor_base = None

        if unet_model_to_export_and_verify.num_classes is not None:
            dummy_y_tensor_base = torch.zeros(1, dtype=torch.long, device='cpu')
        else:
            dummy_y_tensor_base = None
        
        is_ref_tensor_false = torch.tensor(False, dtype=torch.bool, device='cpu')
        direct_unet_args_definitions = [
            ('x_noisy_plus_lq_latent', x_unet_input),
            ('timesteps', dummy_timesteps),
            ('context_placeholder', dummy_context_tensor_base),
            ('class_labels_placeholder', dummy_y_tensor_base),
            ('is_ref_flag_placeholder', is_ref_tensor_false)
        ]
        unet_args_for_export_trace = tuple(val for _, val in direct_unet_args_definitions)
        onnx_input_names_trace = [name for name, _ in direct_unet_args_definitions]

    output_unet_path = Path(args.output_path_unet)
    output_unet_path.parent.mkdir(parents=True, exist_ok=True)

    # Dynamic axes for UNet: static 64x64 spatial dims by default; 3 shared KV symbols by resolution
    if static_spatial and not args.dynamic_batch:
        dynamic_axes_unet = {}
    elif static_spatial and args.dynamic_batch:
        dynamic_axes_unet = {
            'x_noisy_plus_lq_latent': {0: 'batch_size'},
            'timesteps': {0: 'batch_size'},
            'unet_output': {0: 'batch_size'},
        }
    elif args.dynamic_batch:
        dynamic_axes_unet = {
            'x_noisy_plus_lq_latent': {0: 'batch_size', 2: 'latent_height', 3: 'latent_width'},
            'timesteps': {0: 'batch_size'},
            'unet_output': {0: 'batch_size', 2: 'latent_height', 3: 'latent_width'},
        }
    else:
        dynamic_axes_unet = {
            'x_noisy_plus_lq_latent': {2: 'latent_height', 3: 'latent_width'},
            'timesteps': {},
            'unet_output': {2: 'latent_height', 3: 'latent_width'},
        }

    if args.export_mode == "unet_with_external_kv_inputs":
        for i, (_, _, _, seq_len_single) in enumerate(qkv_layers_info_for_onnx):
            k_input_name = onnx_input_names_trace[kv_name_start_idx + i * 2]
            v_input_name = onnx_input_names_trace[kv_name_start_idx + i * 2 + 1]
            res = int(round(math.sqrt(seq_len_single)))
            kv_sym = f"kv_len_{res}" if res * res == seq_len_single else f"kv_len_{seq_len_single}"
            if args.dynamic_batch:
                dynamic_axes_unet[k_input_name] = {0: 'batch_size', 3: kv_sym}
                dynamic_axes_unet[v_input_name] = {0: 'batch_size', 3: kv_sym}
            else:
                dynamic_axes_unet[k_input_name] = {3: kv_sym}
                dynamic_axes_unet[v_input_name] = {3: kv_sym}

    if not output_unet_path.exists() or args.overwrite_existing:
        try:
            with ema_ctx:
                for m in unet_model_to_export_and_verify.modules():
                    if isinstance(m, AttentionBlock):
                        m._onnx_export_4d = use_4d_attention
                    if isinstance(m, GroupNorm32):
                        m._onnx_no_fp32_cast = strip_gn_casts
                try:
                    torch.onnx.export(
                        model_to_export_final,
                        unet_args_for_export_trace,
                        str(output_unet_path),
                        export_params=True,
                        opset_version=export_opset,
                        do_constant_folding=do_constant_folding_unet,
                        input_names=onnx_input_names_trace,
                        output_names=['unet_output'],
                        dynamic_axes=dynamic_axes_unet or None,
                        dynamo=False,
                    )
                finally:
                    for m in unet_model_to_export_and_verify.modules():
                        if isinstance(m, AttentionBlock):
                            m._onnx_export_4d = False
                        if isinstance(m, GroupNorm32):
                            m._onnx_no_fp32_cast = False
            stats = finalize_onnx_model(str(output_unet_path), fuse_groupnorm=fuse_groupnorm)
            print(f"UNet ONNX export successful: {output_unet_path} ({stats})")
        except Exception as e:
            print(f"UNet ONNX export FAILED: {e}")
            import traceback
            traceback.print_exc()
    else:
        print(f"UNet ONNX already exists (skipping): {output_unet_path}")


    # --- Post-Export Verification and Graph Dumping for UNet ---
    if Path(args.output_path_unet).exists():
        print(f"\n--- Post-Export Sanity Checks for UNet ONNX: {args.output_path_unet} ---")
        try:
            onnx_model = onnx.load(str(args.output_path_unet))
            print(f"  Successfully loaded {args.output_path_unet} with onnx.load().")

            # 1. Basic ONNX Checker
            try:
                onnx.checker.check_model(onnx_model)
                print("  ONNX model passed onnx.checker.check_model().")
            except onnx.checker.ValidationError as e_check:
                print(f"  ERROR: ONNX model FAILED onnx.checker.check_model(): {e_check}")
            except Exception as e_generic_check:
                print(f"  ERROR: An unexpected error occurred during onnx.checker.check_model(): {e_generic_check}")

            # 1.1. Try Shape Inference
            try:
                inferred_model = onnx.shape_inference.infer_shapes(onnx_model)
                onnx.checker.check_model(inferred_model) # Check the model again after shape inference
                print("  ONNX model passed shape inference and subsequent check_model().")
                # Optionally, save the model with inferred shapes if you want to inspect it
                # inferred_model_path = Path(args.output_path_unet).with_suffix('.inferred.onnx')
                # onnx.save(inferred_model, str(inferred_model_path))
                # print(f"  Model with inferred shapes saved to: {inferred_model_path}")
                del inferred_model
            except Exception as e_infer:
                print(f"  ERROR during onnx.shape_inference.infer_shapes() or subsequent check: {e_infer}")
                # traceback.print_exc() # Potentially very verbose

            # 2. Save graph as text for inspection
            graph_txt_path = Path(args.output_path_unet).with_suffix('.graph.txt')
            try:
                with open(graph_txt_path, "w") as f:
                    f.write(str(onnx_model.graph))
                print(f"  ONNX graph saved to: {graph_txt_path}")
            except Exception as e_graph_save:
                print(f"  ERROR saving ONNX graph as text: {e_graph_save}")

            # 3. Optional: Save graph as DOT file (requires graphviz)
            # try:
            #     dot_string = net_drawer.GetPydotGraph(onnx_model.graph, name=onnx_model.graph.name, rankdir="TB",
            #                                           node_producer=net_drawer.GetOpNodeProducer("docstring"))
            #     dot_path = Path(args.output_path_unet).with_suffix('.dot')
            #     with open(dot_path, "w") as f:
            #         f.write(dot_string.to_string())
            #     print(f"  ONNX graph DOT representation saved to: {dot_path} (View with Graphviz)")
            # except ImportError:
            #     print("  Skipping DOT graph export: pydot or graphviz not found.")
            # except Exception as e_dot:
            #     print(f"  ERROR saving ONNX graph as DOT: {e_dot}")
            
            # 4. Log input/output node details from the loaded ONNX model
            print("  Model Inputs from ONNX file:")
            for input_tensor in onnx_model.graph.input:
                shape = [str(dim.dim_value) if dim.HasField("dim_value") else dim.dim_param for dim in input_tensor.type.tensor_type.shape.dim]
                print(f"    Name: {input_tensor.name}, Shape: {shape}, Type: {onnx.TensorProto.DataType.Name(input_tensor.type.tensor_type.elem_type)}")

            print("  Model Outputs from ONNX file:")
            for output_tensor in onnx_model.graph.output:
                shape = [str(dim.dim_value) if dim.HasField("dim_value") else dim.dim_param for dim in output_tensor.type.tensor_type.shape.dim]
                print(f"    Name: {output_tensor.name}, Shape: {shape}, Type: {onnx.TensorProto.DataType.Name(output_tensor.type.tensor_type.elem_type)}")


        except Exception as e_load:
            print(f"  ERROR: Could not load or process the exported ONNX file '{args.output_path_unet}' for post-export checks: {e_load}")
            traceback.print_exc()
        print(f"--- End of Post-Export Sanity Checks for UNet ONNX ---")

    if args.export_mode == "unet_with_external_kv_inputs":
        verify_external_kv_inputs_in_onnx(
            str(args.output_path_unet),
            qkv_layers_info_for_onnx,
            expect_exclusive_path_input=not drop_unused_flag_inputs,
        )
    else: 
        print(f"\nVerifying ONNX UNet. Expecting {num_refs_for_verification} baked references in ONNX (for bake_kv mode).")
        verify_baked_kv_in_onnx(str(args.output_path_unet), num_refs_for_verification, unet_model_to_export_and_verify)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Export ReF-LDM's VAE and UNet to ONNX.")
    parser.add_argument('--model_config_path', type=str, required=True, help="Path to the ReF-LDM model config YAML.")
    parser.add_argument('--model_ckpt_path', type=str, required=True, help="Path to the ReF-LDM (UNet) model checkpoint.")
    parser.add_argument('--vae_ckpt_path', type=str, required=True, help="Path to the VQGAN (VAE/first_stage) checkpoint.")
    parser.add_argument('--image_size', type=int, default=512, help="Image size for processing (square images assumed).")
    parser.add_argument('--opset_version', type=int, default=20, help="ONNX opset version (default 20; use 21 with --fuse_groupnorm for native GroupNormalization).")
    parser.add_argument('--dynamic_batch', action='store_true', help="Enable dynamic axes for batch size.")
    parser.add_argument('--dynamic_spatial', dest='static_spatial', action='store_false', help="Keep spatial H/W axes dynamic instead of static 512x512 / 64x64.")
    parser.add_argument('--no_ema', dest='use_ema', action='store_false', help="Disable EMA weights (default exports trained EMA weights).")
    parser.add_argument('--fuse_groupnorm', dest='fuse_groupnorm', action='store_true', help="Fuse decomposed GroupNorm into opset-21 GroupNormalization (slower on CUDA EP; opt-in).")
    parser.add_argument('--keep_flag_inputs', dest='drop_unused_flag_inputs', action='store_false', help="Keep legacy unused bool flag inputs on UNet.")
    parser.add_argument('--legacy_3d_attention', action='store_true', help="Use legacy 3D bmm/Conv1d attention instead of 4D SDPA + Conv2d.")
    parser.add_argument('--keep_gn_casts', action='store_true', help="Keep redundant GroupNorm32 FP32 Cast pairs.")
    parser.add_argument('--include_vq_quantize', action='store_true', help="Include VQGAN VectorQuantizer2 codebook quantization in VAE Decoder.")
    parser.set_defaults(use_ema=True, fuse_groupnorm=False, static_spatial=True, drop_unused_flag_inputs=True)
    parser.add_argument('--output_path_vae_encoder', type=str, default='models_onnx/ref_ldm_vae_encoder.onnx')
    parser.add_argument('--output_path_vae_decoder', type=str, default='models_onnx/ref_ldm_vae_decoder.onnx')
    parser.add_argument('--output_path_unet', type=str, default='models_onnx/ref_ldm_unet_refs.onnx')
    
    parser.add_argument('--export_mode', type=str, default='bake_kv', 
                        choices=['bake_kv', 'base_unet_no_kv', 'unet_with_external_kv_inputs'], 
                        help="Export mode.")
    # Args for 'bake_kv'
    parser.add_argument('--num_refs_for_export', type=int, default=1, help="Num real refs for K,V cache (used in bake_kv mode).")
    parser.add_argument('--ref_images_folder', type=str, default=None, help="Folder with ref images (req if num_refs > 0 in bake_kv mode).")
    parser.add_argument('--reference_kv_scale_factor', type=float, default=1.0, help="Factor to scale baked K,V from references (bake_kv mode) or extracted K/V (external_kv mode, applied during K/V extraction)..")
    parser.add_argument('--average_refs_for_baking', action='store_true', help="If multiple ref images, average their K/V when baking. Default is concatenate.")
    parser.add_argument('--overwrite_existing', action='store_true', help="Overwrite existing ONNX files.")


    cli_args = parser.parse_args()

    if not os.path.exists(cli_args.model_config_path): raise FileNotFoundError(f"Model config not found: {cli_args.model_config_path}")
    if not os.path.exists(cli_args.model_ckpt_path):
        if cli_args.model_ckpt_path == 'refldm.ckpt' and os.path.exists('ckpts/refldm.ckpt'):
            cli_args.model_ckpt_path = 'ckpts/refldm.ckpt'
        else: raise FileNotFoundError(f"UNet checkpoint not found: {cli_args.model_ckpt_path}")
    if not os.path.exists(cli_args.vae_ckpt_path):
        if cli_args.vae_ckpt_path == 'vqgan.ckpt' and os.path.exists('ckpts/vqgan.ckpt'):
            cli_args.vae_ckpt_path = 'ckpts/vqgan.ckpt'
        else: raise FileNotFoundError(f"VAE checkpoint not found: {cli_args.vae_ckpt_path}")
    
    if cli_args.export_mode == 'bake_kv':
        if cli_args.num_refs_for_export < 0: raise ValueError("--num_refs_for_export must be non-negative for bake_kv mode.")
        if cli_args.num_refs_for_export > 0:
            if not cli_args.ref_images_folder: raise ValueError("ref_images_folder is required for num_refs_for_export > 0 in 'bake_kv' mode.")
            if not Path(cli_args.ref_images_folder).is_dir(): raise FileNotFoundError(f"Ref images folder not found: {cli_args.ref_images_folder}")
    elif cli_args.export_mode == 'unet_with_external_kv_inputs':
        if cli_args.num_refs_for_export != 0: print("Warning: --num_refs_for_export is not used in 'unet_with_external_kv_inputs' mode. Set to 0 to avoid confusion.")

    random.seed(42); np.random.seed(42); torch.manual_seed(42)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(42)
    
    export_all_ref_ldm_to_onnx(cli_args)

    print("\n--- Script Finished ---")
    print(f"VAE Encoder ONNX: {cli_args.output_path_vae_encoder}")
    print(f"VAE Decoder ONNX: {cli_args.output_path_vae_decoder}")
    print(f"UNet ONNX: {cli_args.output_path_unet}")
    print("\n--- Usage Notes ---")
    print("  VAE Encoder:")
    print("    Input 'image_input': Batch x 3 x ImgHeight x ImgWidth (image normalized to [-1,1]).")
    print("    Output 'latent_pre_quant_unscaled': Batch x VAE_Z_Channels x LatentH x LatentW (UNscaled).")
    print("  VAE Decoder:")
    print("    Input 'scaled_latent_input': Batch x VAE_Z_Channels x LatentH x LatentW (SCALED by model.scale_factor).")
    print("    Output 'image_output': Batch x 3 x ImgHeight x ImgWidth (image normalized to [-1,1]).")
    print("  UNet:")
    print("    Input 'x_noisy_plus_lq_latent': Batch x UNetInChannels x LatentH x LatentW (LQ part is SCALED).")
    print("    Input 'timesteps': Batch (long tensor).")
    print("    Input 'context_placeholder', 'class_labels_placeholder': Placeholders if model expects them.")
    print("    Input 'is_ref_flag_input' (or 'is_ref_flag_placeholder'): Scalar bool tensor, False for denoising.")
    print("    If exported with 'unet_with_external_kv_inputs' mode:")
    print("      Input 'use_reference_exclusive_path_globally_input': Scalar bool tensor.")
    print("      Inputs 'layer_name_k_ext', 'layer_name_v_ext': For each QKVAttentionLegacy, K/V tensors [NumHeads, ChPerHead, RefSeqLen].")
    print("    Output 'unet_output': Batch x UNetOutChannels x LatentH x LatentW (SCALED latent prediction).")
    print("\n--- Workflow ---")
    print("1. Image (LQ) -> VAE_Encoder_ONNX -> latent_lq_unscaled")
    print("2. latent_lq_scaled = latent_lq_unscaled * scale_factor")
    print("3. (noisy_latent_from_sampler, latent_lq_scaled) -> UNet_ONNX (provide K/V if external mode, other placeholders, is_ref=False) -> unet_output_scaled")
    print("4. Sampler logic with unet_output_scaled -> final_denoised_latent_scaled")
    print("5. final_denoised_latent_scaled -> VAE_Decoder_ONNX -> Restored_Image_normalized")
    print("6. Postprocess Restored_Image_normalized (e.g., to [0,255] uint8)")