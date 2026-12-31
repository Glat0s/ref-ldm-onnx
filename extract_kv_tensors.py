#   **`extract_kv_tensors.py`:**
#    *   Loads the PyTorch ReF-LDM model.
#    *   Takes reference images as input.
#    *   Processes these references through the UNet (with `is_ref=True`) to populate `ldm.cache_kv`.
#    *   Retrieves K and V tensors for each `QKVAttentionLegacy` layer from `ldm.cache_kv`.
#    *   Applies averaging (if multiple references) and the `reference_kv_scale_factor`.
#    *   Saves these K/V tensors into a dictionary (e.g., `{ "module_name_for_qkvattentionlegacy1": {"k": tensor, "v": tensor}, ... }`) to a `.pt` file.

import argparse
from contextlib import nullcontext
import os
from pathlib import Path
import random
import torch
import torch.nn.functional as F
from ldm.modules.diffusionmodules.openaimodel import QKVAttentionLegacy, UNetModel # Ensure UNetModel type hint is correct
from omegaconf import OmegaConf
from PIL import Image
import numpy as np
from ldm.util import instantiate_from_config
from ldm.models.diffusion.ddpm import LatentDiffusion
import ldm.cache_kv as cache_kv_module

# Helper function from export_all_onnx.py
def read_and_normalize_image_pt(image_pil, resize=(512, 512)):
    image = image_pil.convert("RGB")
    if image.size != resize:
        image = image.resize(resize, Image.Resampling.LANCZOS) # Or Resampling.BILINEAR if preferred
    img_np = np.array(image)
    img_np = img_np.astype(np.float32)
    img_tensor = torch.from_numpy(img_np).permute(2, 0, 1)
    image_tensor_norm = img_tensor / 127.5 - 1.0
    return image_tensor_norm.unsqueeze(0)

def extract_kv(args):
    print("Loading ReF-LDM model configuration...")
    model_config_full = OmegaConf.load(args.model_config_path)
    if args.vae_ckpt_path: # Allow VAE path to be optional if model already has it
        model_config_full.model.params.first_stage_config.params.ckpt_path = args.vae_ckpt_path
    
    keys_to_pop_from_ldm_params = [
        'ckpt_path', 'perceptual_loss_config', 'val_loss_run_ddim_steps',
        'val_loss_run_ddim_cfg_scale', 'val_loss_run_ddim_cfg_key', 'scheduler_config'
    ]
    for k_to_pop in keys_to_pop_from_ldm_params:
        model_config_full.model.params.pop(k_to_pop, None)

    print("Instantiating full ReF-LDM model (PyTorch)...")
    model: LatentDiffusion = instantiate_from_config(model_config_full.model)
    
    print(f"Loading ReF-LDM UNet (and VAE if not pre-loaded) weights from: {args.model_ckpt_path}")
    ldm_state_dict = torch.load(args.model_ckpt_path, map_location='cpu', weights_only=False)
    if 'state_dict' in ldm_state_dict: ldm_state_dict = ldm_state_dict['state_dict']
    
    expected_ldm_keys = set(model.state_dict().keys())
    # Sanitize state_dict: only load keys that exist in the current model definition
    filtered_ldm_state_dict = {k: v for k, v in ldm_state_dict.items() if k in expected_ldm_keys}
    
    missing, unexpected = model.load_state_dict(filtered_ldm_state_dict, strict=False) # strict=False is safer
    print(f"ReF-LDM PyTorch model loaded. Missing keys: {len(missing)}, Unexpected keys: {len(unexpected)}")
    if missing: print(f"  Missing keys (first 5): {str(missing[:5])[:200]}...")
    if unexpected: print(f"  Unexpected keys (first 5): {str(unexpected[:5])[:200]}...")

    model.eval()
    model = model.cpu()

    use_ema = getattr(args, "use_ema", True)
    ema_ctx = model.ema_scope("KV Extraction") if (use_ema and getattr(model, "use_ema", False)) else nullcontext()
    unet_model: UNetModel = model.model.diffusion_model # This is the UNetModel instance

    ref_folder = Path(args.ref_images_folder)
    image_extensions = ['*.png', '*.jpg', '*.jpeg', '*.bmp', '*.PNG', '*.JPG', '*.JPEG', '*.BMP']
    all_ref_paths = []
    for ext in image_extensions: all_ref_paths.extend(list(ref_folder.glob(ext)))

    if not all_ref_paths:
        raise ValueError(f"No images found in {ref_folder}.")
    print(f"Found {len(all_ref_paths)} reference images in {ref_folder}. Using all for K/V extraction.")

    real_refs_norm_list = []
    for ref_path in all_ref_paths:
        ref_pil = Image.open(ref_path)
        real_refs_norm_list.append(read_and_normalize_image_pt(ref_pil, resize=(args.image_size, args.image_size)).cpu())
    
    if not real_refs_norm_list:
        raise ValueError("No reference images processed.")
        
    print("Extracting K,V from reference image(s)...")
    dummy_timesteps_for_ref = torch.zeros(1, device='cpu').long()
    
    cache_kv_module.mode = 'save'
    cache_kv_module.clear_cache()

    unet_in_channels = unet_model.in_channels
    if unet_in_channels is None and hasattr(unet_model, 'input_blocks') and hasattr(unet_model.input_blocks[0][0], 'in_channels'):
        # For UNetModel, in_channels is directly an attribute.
        # This fallback is just in case, but should not be needed if UNetModel is standard.
        pass


    with ema_ctx:
        for i, ref_norm_single in enumerate(real_refs_norm_list):
            print(f"  Processing reference image {i+1}/{len(real_refs_norm_list)} ({all_ref_paths[i].name})...")
            with torch.no_grad():
                # The LatentDiffusion model's get_input handles VAE encoding and scaling.
                # We need the latent that would be fed to the UNet as a condition.
                # For `is_ref=True`, the UNet's `x` input *is* the reference latent.
                # This reference latent comes from `model.encode_first_stage(ref_norm_single)`
                # and then might need padding to match `unet_model.in_channels`.

                c_ref_latent_unscaled = model.encode_first_stage(ref_norm_single) # [1, vae_z_channels, H/8, W/8]

                # The UNetModel's `x` input during `is_ref=True` pass needs to match `unet_model.in_channels`.
                # The `LatentDiffusion.apply_model` normally prepares this.
                # For direct call:
                ref_latent_for_unet = c_ref_latent_unscaled
                
                # Check if unet_in_channels is available
                if unet_model.in_channels is None:
                    raise ValueError("UNetModel.in_channels is None. Cannot determine padding for reference latent.")

                pad_channels = unet_model.in_channels - ref_latent_for_unet.shape[1]
                if pad_channels < 0:
                     raise ValueError(f"Ref latent channel {ref_latent_for_unet.shape[1]} > UNet input channels {unet_model.in_channels}")
                elif pad_channels > 0:
                    ref_latent_for_unet = F.pad(ref_latent_for_unet, (0,0,0,0,0,pad_channels), mode='constant', value=0)

                # Run through UNet with is_ref=True to populate cache_kv
                # The UNetModel.forward will set is_ref_pass=True for QKVAttentionLegacy
                _ = unet_model(ref_latent_for_unet, dummy_timesteps_for_ref, context=None, is_ref=True) 
    
    extracted_kv_map = {}
    AVERAGE_REFS = args.average_refs # Use arg for averaging
    num_processed_refs = len(real_refs_norm_list)

    # Iterate through QKVAttentionLegacy modules in the UNet to retrieve cached K/V
    for name, module in unet_model.named_modules(): # `name` is the full path, e.g., "input_blocks.0.1.attention"
        if isinstance(module, QKVAttentionLegacy):
            k_list_for_layer = cache_kv_module.k.get(id(module), [])
            v_list_for_layer = cache_kv_module.v.get(id(module), [])

            if k_list_for_layer and v_list_for_layer:
                # k_list_for_layer elements are [num_heads, ch_per_head, ref_len_single_img]
                # (since batch_size was 1 during ref processing, first dim of saved tensor is num_heads)
                
                if AVERAGE_REFS and num_processed_refs > 1:
                    stacked_k = torch.stack(k_list_for_layer, dim=0) # [NumRefs, num_heads, C_h, L_one_ref]
                    final_k_for_saving = torch.mean(stacked_k, dim=0) * args.reference_kv_scale_factor
                    
                    stacked_v = torch.stack(v_list_for_layer, dim=0)
                    final_v_for_saving = torch.mean(stacked_v, dim=0) * args.reference_kv_scale_factor
                elif k_list_for_layer: # Single reference or no averaging, or already averaged by stacking then mean
                    # If multiple refs but not averaging, concatenate them.
                    if not AVERAGE_REFS and num_processed_refs > 1:
                        final_k_for_saving = torch.cat(k_list_for_layer, dim=-1) * args.reference_kv_scale_factor
                        final_v_for_saving = torch.cat(v_list_for_layer, dim=-1) * args.reference_kv_scale_factor
                    else: # Single ref or already averaged
                        final_k_for_saving = k_list_for_layer[0].clone().detach() * args.reference_kv_scale_factor
                        final_v_for_saving = v_list_for_layer[0].clone().detach() * args.reference_kv_scale_factor
                else:
                    print(f"  Skipping layer {name}: No K/V found in cache.")
                    continue

                extracted_kv_map[name] = { # Use the full module name as the key
                    'k': final_k_for_saving.cpu(),
                    'v': final_v_for_saving.cpu()
                }
                # print(f"  Extracted K/V for {name}, K shape: {final_k_for_saving.shape}")
            # else:
            #     print(f"  Warning: No K/V cache found globally for layer {name} (id: {id(module)}) during extraction.")


    cache_kv_module.clear_cache()
    cache_kv_module.mode = None 

    output_kv_path = Path(args.output_kv_file)
    output_kv_path.parent.mkdir(parents=True, exist_ok=True)
    save_payload = {
        "kv_map": extracted_kv_map,
        "image_size": args.image_size, # Store for context
        "reference_kv_scale_factor": args.reference_kv_scale_factor, # Store for context
        "source_ref_images_folder": str(args.ref_images_folder)
    }
    torch.save(save_payload, str(output_kv_path))
    print(f"Saved extracted K/V tensors and metadata to: {output_kv_path}")
    print(f"  Total QKVAttentionLegacy layers with K/V: {len(extracted_kv_map)}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Extract K/V tensors from ReF-LDM UNet for reference images.")
    parser.add_argument('--model_config_path', type=str, required=True, help="Path to the ReF-LDM model config YAML.")
    parser.add_argument('--model_ckpt_path', type=str, required=True, help="Path to the ReF-LDM (UNet) model checkpoint.")
    parser.add_argument('--vae_ckpt_path', type=str, required=True, help="Path to the VQGAN (VAE/first_stage) checkpoint.")
    parser.add_argument('--image_size', type=int, default=512, help="Image size for processing references.")
    parser.add_argument('--ref_images_folder', type=str, required=True, help="Folder with reference images for one person/subject.")
    parser.add_argument('--output_kv_file', type=str, required=True, help="Path to save the .pt file with K/V tensors and metadata.")
    parser.add_argument('--reference_kv_scale_factor', type=float, default=1.0, help="Factor to scale K,V from references. For 'max focus', set this high or use exclusive path during inference.")
    parser.add_argument('--average_refs', action='store_true', help="If multiple reference images, average their K/V. Otherwise, concatenate K/V if not averaging.")
    parser.add_argument('--no_ema', dest='use_ema', action='store_false', help="Disable EMA weights (default uses EMA weights matching official inference).")
    parser.set_defaults(use_ema=True)
    
    cli_args = parser.parse_args()

    if not Path(cli_args.model_config_path).exists(): raise FileNotFoundError(f"Model config not found: {cli_args.model_config_path}")
    if not Path(cli_args.model_ckpt_path).exists(): raise FileNotFoundError(f"UNet checkpoint not found: {cli_args.model_ckpt_path}")
    if not Path(cli_args.vae_ckpt_path).exists(): raise FileNotFoundError(f"VAE checkpoint not found: {cli_args.vae_ckpt_path}")
    if not Path(cli_args.ref_images_folder).is_dir(): raise FileNotFoundError(f"Ref images folder not found: {cli_args.ref_images_folder}")

    random.seed(42); np.random.seed(42); torch.manual_seed(42)
    extract_kv(cli_args)
    print("K/V extraction finished.")