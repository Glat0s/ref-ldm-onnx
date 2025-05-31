# In export_all_onnx.py

import argparse
import os
from pathlib import Path
import random
import traceback 

import torch
import torch.nn.functional as F
from ldm.modules.diffusionmodules.openaimodel import QKVAttentionLegacy #, UNetModel # UNetModel for type hint
from omegaconf import OmegaConf
from PIL import Image
import numpy as np

from ldm.util import instantiate_from_config
from ldm.models.diffusion.ddpm import LatentDiffusion #, DiffusionWrapper
from ldm.models.autoencoder import VQModelInterface
import ldm.cache_kv as cache_kv_module

import onnx
from onnx import numpy_helper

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
    def __init__(self, first_stage_model: VQModelInterface, scale_factor: float):
        super().__init__()
        self.first_stage_model = first_stage_model
        if isinstance(scale_factor, torch.Tensor):
            self.scale_factor = scale_factor.float().item() if scale_factor.numel() == 1 else scale_factor.float()
        else:
            self.scale_factor = float(scale_factor)

    def forward(self, scaled_latent: torch.Tensor) -> torch.Tensor:
        z_unscaled = scaled_latent / self.scale_factor
        quant_after_post_quant_conv = self.first_stage_model.post_quant_conv(z_unscaled)
        reconstruction = self.first_stage_model.decoder(quant_after_post_quant_conv)
        return reconstruction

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
            
            # Attempt to find corresponding ONNX initializers
            # This naming convention is an assumption based on common exporter behavior.
            # PyTorch module names like 'input_blocks.0.sub.attention'
            # might become initializers like 'input_blocks_0_sub_attention_baked_k'
            # Or, if buffers are top-level parameters: 'input_blocks.0.sub.attention.baked_k'
            
            # Try a few common naming patterns for buffers when exported
            possible_onnx_k_names = [
                pt_name + ".baked_k",  # Direct attribute access style
                pt_name.replace('.', '_') + "_baked_k" # Flattened style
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
                    # print(f"  SUCCESS: Values for baked_k & baked_v match for PyTorch layer '{pt_name}' and ONNX initializers '{found_onnx_k_name}', '{found_onnx_v_name}'.")
                else:
                    mismatched_value_layers_count += 1
                    print(f"  WARNING: Value mismatch for PyTorch layer '{pt_name}'.")
                    if not k_match: print(f"    Baked_k differs. PyTorch sum: {pt_baked_k_np.sum()}, ONNX sum: {onnx_k_tensor_np.sum()}")
                    if not v_match: print(f"    Baked_v differs. PyTorch sum: {pt_baked_v_np.sum()}, ONNX sum: {onnx_v_tensor_np.sum()}")
            elif expected_num_refs > 0 : # PyTorch has baked values, but not found in ONNX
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
        else: # verified_layers_count == 0 and mismatched_value_layers_count == 0, but pytorch_baked_layers_count > 0
            print("ERROR: No ONNX initializers could be matched by name for PyTorch layers that have baked K/V. Check ONNX naming.")
            return False
            
    else: # expected_num_refs == 0
        if pytorch_baked_layers_count > 0:
            print(f"ERROR: {pytorch_baked_layers_count} PyTorch layers have baked K/V, but none were expected (num_refs_for_export was 0).")
            return False
        # Additionally check if any unexpected baked_k/v appear in ONNX
        onnx_initializers_with_baked_k = [name for name in initializers if name.endswith(".baked_k") or "_baked_k" in name]
        onnx_initializers_with_baked_v = [name for name in initializers if name.endswith(".baked_v") or "_baked_v" in name]
        if len(onnx_initializers_with_baked_k) > 0 or len(onnx_initializers_with_baked_v) > 0:
            print(f"ERROR: Found {len(onnx_initializers_with_baked_k)} baked_k and {len(onnx_initializers_with_baked_v)} baked_v initializers in ONNX, but none were expected.")
            return False
        print("SUCCESS: No K/V baked into PyTorch model and no unexpected baked_k/v initializers found in ONNX, as expected (num_refs_for_export was 0).")
        return True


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

    # --- UNet model that will be modified by baking ---
    # The original_unet_pytorch_model_for_verification will be model.model.diffusion_model *after* baking,
    # as we want to compare the baked state in PyTorch with ONNX.
    unet_model_to_export_and_verify = model.model.diffusion_model

    vae: VQModelInterface = model.first_stage_model
    scale_factor_val = model.scale_factor
    print(f"Using VAE from first_stage_model and scale_factor: {scale_factor_val}")
    
    # ... (VAE Export logic - no changes needed here, assuming it's correct) ...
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
    dynamic_axes_encoder = {
        'image_input': {0: 'batch_size', 2: 'height', 3: 'width'},
        'latent_pre_quant_unscaled': {0: 'batch_size', 2: 'latent_height', 3: 'latent_width'}
    } if args.dynamic_batch else {'image_input': {2: 'height', 3: 'width'}, 'latent_pre_quant_unscaled': {2: 'latent_height', 3: 'latent_width'}}
    if not output_encoder_path.exists():
        try:
            torch.onnx.export(vae_encoder_wrapper, dummy_image_input_encoder, str(output_encoder_path), export_params=True, opset_version=args.opset_version, do_constant_folding=True, input_names=['image_input'], output_names=['latent_pre_quant_unscaled'], dynamic_axes=dynamic_axes_encoder)
            print(f"VAE Encoder ONNX export successful: {output_encoder_path}")
        except Exception as e: print(f"VAE Encoder ONNX export FAILED: {e}"); traceback.print_exc()
    else: print(f"VAE Encoder ONNX already exists: {output_encoder_path}")

    print("\n--- Exporting VAE Decoder ---")
    latent_H_for_unet, latent_W_for_unet = args.image_size // 8, args.image_size // 8
    vae_z_channels = model_config_full.model.params.first_stage_config.params.ddconfig.z_channels
    dummy_scaled_latent_input_decoder = torch.randn(1, vae_z_channels, latent_H_for_unet, latent_W_for_unet).cpu()
    vae_decoder_wrapper = VAEDecoderONNXWrapper(vae, scale_factor_val).eval().cpu()
    output_decoder_path = Path(args.output_path_vae_decoder)
    output_decoder_path.parent.mkdir(parents=True, exist_ok=True)
    dynamic_axes_decoder = {
        'scaled_latent_input': {0: 'batch_size', 2: 'latent_height', 3: 'latent_width'},
        'image_output': {0: 'batch_size', 2: 'output_height', 3: 'output_width'}
    } if args.dynamic_batch else {'scaled_latent_input': {2: 'latent_height', 3: 'latent_width'},'image_output': {2: 'output_height', 3: 'output_width'}}
    if not output_decoder_path.exists():
        try:
            torch.onnx.export(vae_decoder_wrapper, dummy_scaled_latent_input_decoder, str(output_decoder_path), export_params=True, opset_version=args.opset_version, do_constant_folding=True, input_names=['scaled_latent_input'], output_names=['image_output'], dynamic_axes=dynamic_axes_decoder)
            print(f"VAE Decoder ONNX export successful: {output_decoder_path}")
        except Exception as e: print(f"VAE Decoder ONNX export FAILED: {e}"); traceback.print_exc()
    else: print(f"VAE Decoder ONNX already exists: {output_decoder_path}")

    # --- UNet Export ---
    print("\n--- Exporting UNet ---")
    unet_in_channels = unet_model_to_export_and_verify.in_channels
    unet_out_channels = unet_model_to_export_and_verify.out_channels
    vae_actual_latent_channels = model_config_full.model.params.first_stage_config.params.ddconfig.z_channels
    
    dummy_lq_pil = Image.new("RGB", (args.image_size, args.image_size), color="gray")
    dummy_lq_norm = read_and_normalize_image_onnx(dummy_lq_pil, resize=(args.image_size, args.image_size)).cpu()
    num_real_refs_to_use = args.num_refs_for_export
    real_refs_norm_list = []

    if num_real_refs_to_use > 0:
        # ... (reference image loading logic - unchanged) ...
        if not args.ref_images_folder or not Path(args.ref_images_folder).is_dir():
            raise ValueError("--ref_images_folder must be a valid directory when num_refs_for_export > 0.")
        ref_folder = Path(args.ref_images_folder)
        image_extensions = ['*.png', '*.jpg', '*.jpeg', '*.bmp', '*.PNG', '*.JPG', '*.JPEG', '*.BMP']
        all_ref_paths = []
        for ext in image_extensions: all_ref_paths.extend(list(ref_folder.glob(ext)))
        if len(all_ref_paths) < num_real_refs_to_use:
            raise ValueError(f"Not enough images in {ref_folder} to satisfy num_refs_for_export={num_real_refs_to_use}.")
        selected_ref_paths = random.sample(all_ref_paths, num_real_refs_to_use)
        print(f"Selected reference images for UNet export: {[p.name for p in selected_ref_paths]}")
        for ref_path in selected_ref_paths:
            ref_pil = Image.open(ref_path)
            real_refs_norm_list.append(read_and_normalize_image_onnx(ref_pil, resize=(args.image_size, args.image_size)).cpu())
        real_refs_cat_norm = torch.cat(real_refs_norm_list, dim=-1)
    else:
        real_refs_cat_norm = torch.zeros(1, 3, args.image_size, args.image_size * 1, device='cpu')

    dummy_timesteps = torch.randint(0, model.num_timesteps, (1,), device='cpu').long()
    dummy_noisy_latent = torch.randn(1, unet_out_channels, latent_H_for_unet, latent_W_for_unet, device='cpu')

    if model.use_cache_kv and num_real_refs_to_use > 0:
        print(f"Pre-populating K,V cache with {num_real_refs_to_use} real reference image(s)...")
        with torch.no_grad():
            c_ref_latent_cat_unscaled = model.encode_first_stage(real_refs_cat_norm)
        cache_kv_module.mode = 'save'
        cache_kv_module.clear_cache()
        single_ref_latent_width_dim = latent_W_for_unet
        latent_refs_list_unscaled = list(c_ref_latent_cat_unscaled.split(single_ref_latent_width_dim, dim=-1))
        xc_channel_dim_for_ref_padding = unet_in_channels
        for i, ref_latent_single_unscaled in enumerate(latent_refs_list_unscaled):
            pad_channels = xc_channel_dim_for_ref_padding - ref_latent_single_unscaled.shape[1]
            if pad_channels < 0: raise ValueError(f"Ref latent channel {ref_latent_single_unscaled.shape[1]} > target UNet input {xc_channel_dim_for_ref_padding}")
            ref_latent_padded_unscaled = F.pad(ref_latent_single_unscaled, (0, 0, 0, 0, 0, pad_channels))
            with torch.no_grad():
                 _ = unet_model_to_export_and_verify(ref_latent_padded_unscaled, torch.zeros_like(dummy_timesteps), context=None, is_ref=True)
        
        # Baking step
        print("Baking K,V cache into UNet attention layers for ONNX export...")

        # Use the scale factor from args
        #print(f"INFO: Using Reference K,V Amplification (Scale Factor): {args.reference_kv_scale_factor}")


        AVERAGE_BAKED_REFS = True # New flag
        print(f"INFO: Using REFERENCE_KV_SCALE_FACTOR: {args.reference_kv_scale_factor}, AVERAGE_BAKED_REFS: {AVERAGE_BAKED_REFS}")

        for name, module in unet_model_to_export_and_verify.named_modules():
            if isinstance(module, QKVAttentionLegacy):
                k_list_for_layer = cache_kv_module.k.get(id(module), [])
                v_list_for_layer = cache_kv_module.v.get(id(module), [])

                if k_list_for_layer and v_list_for_layer:
                    if AVERAGE_BAKED_REFS and len(k_list_for_layer) > 1:
                        # Average across the different reference images for this layer
                        stacked_k = torch.stack(k_list_for_layer, dim=0) # NumRefs, H, C_h, L_one_ref
                        final_k_for_baking = torch.mean(stacked_k, dim=0) * args.reference_kv_scale_factor
                        
                        stacked_v = torch.stack(v_list_for_layer, dim=0)
                        final_v_for_baking = torch.mean(stacked_v, dim=0) * args.reference_kv_scale_factor
                        
                        # bake_kv expects lists, so wrap the single averaged tensor in a list
                        module.bake_kv([final_k_for_baking.detach().clone()], [final_v_for_baking.detach().clone()])
                    else:
                        # Original behavior (concatenate) or single ref
                        scaled_k_list = [k.clone().detach() * args.reference_kv_scale_factor for k in k_list_for_layer]
                        scaled_v_list = [v.clone().detach() * args.reference_kv_scale_factor for v in v_list_for_layer]
                        module.bake_kv(scaled_k_list, scaled_v_list)
                else:
                    module.bake_kv([], [])

                    print(f"Warning: No K/V cache found globally for layer {name} (id: {id(module)}) during baking.")
        print("Finished baking K,V into UNet.")
        cache_kv_module.clear_cache()
        cache_kv_module.mode = None 
    
    elif not model.use_cache_kv:
        print("model.use_cache_kv is False. K,V cache will not be populated or baked.")
    else: 
        print("model.use_cache_kv is True, but num_refs_for_export is 0. Ensuring no stale baked K/V.")
        for name, module in unet_model_to_export_and_verify.named_modules(): # Use the same UNet instance
            if isinstance(module, QKVAttentionLegacy): module.bake_kv([], [])
        cache_kv_module.clear_cache()
        cache_kv_module.mode = 'use' # Should use empty cache

    # Prepare inputs for UNet export
    with torch.no_grad():
        lq_latent_encoded_unscaled = model.encode_first_stage(dummy_lq_norm)
        lq_latent_scaled = model.get_first_stage_encoding(lq_latent_encoded_unscaled).cpu()
    expected_lq_latent_channels = unet_in_channels - unet_out_channels
    if lq_latent_scaled.shape[1] != expected_lq_latent_channels:
        if expected_lq_latent_channels == 0: lq_latent_scaled = torch.empty(1, 0, latent_H_for_unet, latent_W_for_unet, device='cpu')
        elif expected_lq_latent_channels > 0: lq_latent_scaled = torch.zeros(1, expected_lq_latent_channels, latent_H_for_unet, latent_W_for_unet, device='cpu')
        else: raise ValueError(f"Cannot handle expected_lq_latent_channels = {expected_lq_latent_channels}")
    x_unet_input = torch.cat([dummy_noisy_latent, lq_latent_scaled], dim=1)
    if x_unet_input.shape[1] != unet_in_channels:
        raise ValueError(f"Final UNet input channel mismatch. Expected {unet_in_channels}, got {x_unet_input.shape[1]}")
    unet_args_for_export = (x_unet_input, dummy_timesteps, None, None, False)
    
    output_unet_path = Path(args.output_path_unet)
    output_unet_path.parent.mkdir(parents=True, exist_ok=True)
    print(f"Exporting UNet to ONNX: {output_unet_path}")
    try:
        torch.onnx.export(
            unet_model_to_export_and_verify, unet_args_for_export, str(output_unet_path), # Use the baked UNet
            export_params=True, opset_version=args.opset_version, do_constant_folding=True,
            input_names=['x_noisy_plus_lq_latent', 'timesteps', 'context_placeholder', 'class_labels_placeholder', 'is_ref_flag_placeholder'],
            output_names=['unet_output'],
            dynamic_axes={
                'x_noisy_plus_lq_latent': {0: 'batch_size', 2: 'latent_height', 3: 'latent_width'},
                'timesteps': {0: 'batch_size'},
                'unet_output': {0: 'batch_size', 2: 'latent_height', 3: 'latent_width'}
            } if args.dynamic_batch else {
                'x_noisy_plus_lq_latent': {2: 'latent_height', 3: 'latent_width'},
                'unet_output': {2: 'latent_height', 3: 'latent_width'}
            }
        )
        print(f"UNet ONNX export successful: {output_unet_path}")
    except Exception as e:
        print(f"UNet ONNX export FAILED: {e}")
        traceback.print_exc()

    # <<< VERIFICATION STEP >>>
    # Pass the UNet model instance that *has undergone* the baking process
    verify_baked_kv_in_onnx(str(output_unet_path), num_real_refs_to_use, unet_model_to_export_and_verify)


if __name__ == "__main__":
    # ... (arg parsing and path validation remains the same) ...
    parser = argparse.ArgumentParser(description="Export ReF-LDM's VAE and UNet to ONNX.")
    parser.add_argument('--model_config_path', type=str, required=True, help="Path to the ReF-LDM model config YAML.")
    parser.add_argument('--model_ckpt_path', type=str, required=True, help="Path to the ReF-LDM (UNet) model checkpoint.")
    parser.add_argument('--vae_ckpt_path', type=str, required=True, help="Path to the VQGAN (VAE/first_stage) checkpoint.")
    parser.add_argument('--image_size', type=int, default=512, help="Image size for processing.")
    parser.add_argument('--opset_version', type=int, default=14, help="ONNX opset version.")
    parser.add_argument('--dynamic_batch', action='store_true', help="Enable dynamic axes.")
    parser.add_argument('--output_path_vae_encoder', type=str, default='models_onnx/ref_ldm_vae_encoder.onnx')
    parser.add_argument('--output_path_vae_decoder', type=str, default='models_onnx/ref_ldm_vae_decoder.onnx')
    parser.add_argument('--output_path_unet', type=str, default='models_onnx/ref_ldm_unet_refs.onnx')
    parser.add_argument('--num_refs_for_export', type=int, default=1, help="Num real refs for K,V cache (0 to skip).")
    parser.add_argument('--ref_images_folder', type=str, default=None, help="Folder with ref images (req if num_refs > 0).")
    parser.add_argument('--reference_kv_scale_factor', type=float, default=10.0, help="Factor to amplify/scale baked K,V from references.")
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
    if cli_args.num_refs_for_export < 0: raise ValueError("num_refs_for_export must be non-negative.")
    if cli_args.num_refs_for_export > 0:
        if not cli_args.ref_images_folder: raise ValueError("ref_images_folder is required for num_refs_for_export > 0.")
        if not Path(cli_args.ref_images_folder).is_dir(): raise FileNotFoundError(f"Ref images folder not found: {cli_args.ref_images_folder}")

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
    print("    Input 'context_placeholder', 'class_labels_placeholder', 'is_ref_flag_placeholder': Placeholders, set to False for 'is_ref_flag' during denoising.")
    print("    Output 'unet_output': Batch x UNetOutChannels x LatentH x LatentW (SCALED latent prediction).")
    print("\n--- Workflow ---")
    print("1. Image (LQ) -> VAE_Encoder_ONNX -> latent_lq_unscaled")
    print("2. latent_lq_scaled = latent_lq_unscaled * scale_factor")
    print("3. (noisy_latent_from_sampler, latent_lq_scaled) -> UNet_ONNX (provide dummy/None for context/class, is_ref=False) -> unet_output_scaled")
    print("4. Sampler logic with unet_output_scaled -> final_denoised_latent_scaled")
    print("5. final_denoised_latent_scaled -> VAE_Decoder_ONNX -> Restored_Image_normalized")
    print("6. Postprocess Restored_Image_normalized (e.g., to [0,255] uint8)")