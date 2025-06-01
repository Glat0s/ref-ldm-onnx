# FILE: d:\ref-ldm-onnx\inference-new_incomplete.py
import argparse
from pathlib import Path
from omegaconf import OmegaConf
from PIL import Image
import numpy as np
import torch
from torchvision.transforms.functional import pil_to_tensor, to_pil_image

from ldm.util import instantiate_from_config
from ldm.models.diffusion.ddim import DDIMSampler # Ensure this DDIMSampler can handle new args

device = torch.device('cuda') if torch.cuda.is_available() else torch.device('cpu')

def parse_args():
    parser = argparse.ArgumentParser()
    # Image paths (from original inference.py)
    parser.add_argument('--output_path', type=str, default='result.png', help="Path to save the generated image.")
    parser.add_argument('--lq_path', type=str, default='assets/demo/lq.png', help="Path to the low-quality input image.")
    parser.add_argument('--ref_paths', nargs='+', default=['assets/demo/ref0.png', 'assets/demo/ref1.png', 'assets/demo/ref2.png', 'assets/demo/ref3.png'], help="Paths to the reference images.")
    # Model paths (from original inference.py)
    parser.add_argument('--model_config_path', type=str, default='configs/refldm.yaml', help="Path to the model configuration YAML file.")
    parser.add_argument('--model_ckpt_path', type=str, default='ckpts/refldm.ckpt', help="Path to the Latent Diffusion Model checkpoint.")
    parser.add_argument('--vae_ckpt_path', type=str, default='ckpts/vqgan.ckpt', help="Path to the VAE checkpoint (if not specified in model config or to override).")
    # Inference settings (from original inference.py)
    parser.add_argument('--ddim_step', type=int, default=50, help="Number of DDIM steps.")
    parser.add_argument('--ddim_schedule', type=str, default='uniform_trailing', help="DDIM schedule type (e.g., 'uniform_trailing', 'linear', 'cosine').")
    parser.add_argument('--cfg_scale', type=float, default=1.5, help="Scale for classifier-free guidance.")
    parser.add_argument('--seed', type=int, default=2024, help="Random seed for generation.")

    # New arguments for external K/V and exclusive path
    parser.add_argument('--external_kv_file', type=str, default=None,
                        help="Path to .pt file with external K/V tensors for a specific reference set.")
    parser.add_argument('--use_reference_exclusive_path', action='store_true',
                        help="Use exclusive reference path in attention for max focus (requires external K/V).")
    args = parser.parse_args()
    return args

def read_and_normalize_image(image_path, resize=(512, 512)):
    image_path_str = str(image_path) # Ensure it's a string for PIL
    image = Image.open(image_path_str)
    image = image.convert("RGB")
    if image.size != resize:
        image = image.resize(resize, Image.Resampling.LANCZOS) # Using LANCZOS for potentially better quality
    image_tensor = pil_to_tensor(image)
    image_tensor = image_tensor / 127.5 - 1.0  # Normalize [0, 255] to [-1, 1]
    return image_tensor

def main():
    args = parse_args()
    print(f"Using device: {device}")

    # Load model
    print(f"Loading model config from: {args.model_config_path}")
    model_config = OmegaConf.load(args.model_config_path)
    
    # Set VAE checkpoint path in config if provided
    if args.vae_ckpt_path and hasattr(model_config.model.params, 'first_stage_config') and \
       hasattr(model_config.model.params.first_stage_config, 'params') and \
       hasattr(model_config.model.params.first_stage_config.params, 'ckpt_path'):
        print(f"Overriding VAE checkpoint path with: {args.vae_ckpt_path}")
        model_config.model.params.first_stage_config.params.ckpt_path = args.vae_ckpt_path
    
    # Remove keys not needed for inference or that might cause issues if present from training
    keys_to_pop_from_model_params = ['ckpt_path', 'perceptual_loss_config', 'scheduler_config', 
                                     'val_loss_run_ddim_steps', 'val_loss_run_ddim_cfg_scale', 
                                     'val_loss_run_ddim_cfg_key']
    if hasattr(model_config.model, 'params'):
        for k in keys_to_pop_from_model_params:
            model_config.model.params.pop(k, None)
        
    print("Instantiating LatentDiffusion model...")
    model = instantiate_from_config(model_config.model) # model is LatentDiffusion
    
    print(f"Loading LDM checkpoint from: {args.model_ckpt_path}")
    ldm_ckpt = torch.load(args.model_ckpt_path, map_location="cpu")
    if "state_dict" in ldm_ckpt:
        ldm_ckpt = ldm_ckpt["state_dict"]

    # Filter state_dict for safety and compatibility
    model_state_dict = model.state_dict()
    filtered_ckpt = {}
    for k, v in ldm_ckpt.items():
        if k in model_state_dict:
            if model_state_dict[k].shape == v.shape:
                filtered_ckpt[k] = v
            else:
                print(f"Warning: Shape mismatch for key {k}, skipping. Model: {model_state_dict[k].shape}, Ckpt: {v.shape}")
        # else: # Optionally print keys in checkpoint but not in model
        #     print(f"Warning: Key {k} from checkpoint not found in current model, skipping.")

    missing, unexpected = model.load_state_dict(filtered_ckpt, strict=False)
    print(f"LDM Checkpoint loaded. Missing keys: {len(missing)}, Unexpected keys: {len(unexpected)}")
    if missing: print(f"  Missing LDM keys (first 5): {str(missing[:5])[:200]}...")
    if unexpected: print(f"  Unexpected LDM keys (first 5): {str(unexpected[:5])[:200]}...")
    
    model.to(device)
    model.eval() # IMPORTANT: Set model to evaluation mode

    # Instantiate sampler AFTER model is on device and in eval mode
    sampler = DDIMSampler(model, print_tqdm=True, schedule=args.ddim_schedule)
    
    external_kv_map_loaded = None
    if args.external_kv_file:
        kv_file_path = Path(args.external_kv_file)
        if kv_file_path.exists():
            print(f"Loading external K/V from: {kv_file_path}")
            # K/V map is loaded to CPU first, model layers will move to GPU as needed
            kv_payload = torch.load(kv_file_path, map_location='cpu') 
            external_kv_map_loaded = kv_payload.get("kv_map")
            if external_kv_map_loaded:
                 print(f"  Successfully loaded K/V map for {len(external_kv_map_loaded)} layers.")
                 # Example: Move to device here if preferred, though QKVAttentionLegacy also handles it
                 # for k_layer, kv_pair in external_kv_map_loaded.items():
                 #     if 'k' in kv_pair and kv_pair['k'] is not None: kv_pair['k'] = kv_pair['k'].to(device)
                 #     if 'v' in kv_pair and kv_pair['v'] is not None: kv_pair['v'] = kv_pair['v'].to(device)
            else:
                print(f"  Warning: 'kv_map' not found in {kv_file_path}. Proceeding without external K/V.")
        else:
            print(f"Warning: External K/V file not found: {args.external_kv_file}. Proceeding without external K/V.")

    # Determine latent shape (C, H, W for the latent space)
    # model.image_size in LatentDiffusion refers to the latent spatial dimension (e.g., 64 for 512px image_size with 8x downsampling)
    latent_channels = model.model.diffusion_model.out_channels # Channels of the UNet output / latent
    latent_H = model.image_size 
    latent_W = model.image_size 
    latent_shape_correct = [latent_channels, latent_H, latent_W]

    torch.manual_seed(args.seed)
    # Initial latent noise xT for the sampler
    xT = torch.randn([1, *latent_shape_correct], device=device) # Batch size 1

    # --- Inference ---
    torch.set_grad_enabled(False) # Disable gradients for inference

    # Prepare conditioning inputs
    lq_image_tensor = read_and_normalize_image(args.lq_path)
    
    # Concatenate reference images along the width dimension if multiple are provided
    ref_image_tensors_list = [read_and_normalize_image(p) for p in args.ref_paths]
    ref_image_tensor = torch.cat(ref_image_tensors_list, dim=-1) # Concatenate along width (axis=2)

    # Create conditioning dictionary `c`
    c = {
        'lq_image': lq_image_tensor.unsqueeze(0).to(device),
        'ref_image': ref_image_tensor.unsqueeze(0).to(device),
    }
    
    # Encode condition from image to latent space using the model's method
    # This typically involves VAE encoding for image conditions
    c = model.get_learned_conditioning(c)

    # Prepare unconditional conditioning `uc` for Classifier-Free Guidance
    uc = None
    if args.cfg_scale != 1.0:
        uc = {}
        for k_cond in c.keys():
            uc[k_cond] = c[k_cond].detach().clone()
        # For Ref-LDM, null condition for 'ref_image' means zeroing it out
        if 'ref_image' in uc:
            uc['ref_image'] = torch.zeros_like(uc['ref_image'])
        # If other conditions need specific null versions, handle them here
        # For example, if 'lq_image' should also be nulled for unconditional:
        # if 'lq_image' in uc:
        #     uc['lq_image'] = torch.zeros_like(uc['lq_image'])


    print("Starting DDIM sampling...")
    with model.ema_scope(): # Use EMA weights if available and configured in model
        # Convert boolean arg to tensor for the sampler if it expects a tensor
        use_exclusive_path_tensor = None
        if args.use_reference_exclusive_path: # True or False
            use_exclusive_path_tensor = torch.tensor(args.use_reference_exclusive_path, device=device, dtype=torch.bool)
        else: # Default to False tensor if not specified or False
            use_exclusive_path_tensor = torch.tensor(False, device=device, dtype=torch.bool)

        output_latent, _ = sampler.sample(
            S=args.ddim_step,
            batch_size=1, # Corresponds to xT batch size
            shape=latent_shape_correct,
            conditioning=c,
            unconditional_conditioning=uc,
            unconditional_guidance_scale=args.cfg_scale,
            x_T=xT,
            verbose=False, # Set to True for more detailed tqdm from sampler
            external_kv_map=external_kv_map_loaded,
            use_reference_exclusive_path_globally=use_exclusive_path_tensor
        )
    
    print("Decoding output latent to image...")
    # Decode the output latent from the sampler back to image space
    output_image = model.decode_first_stage(output_latent)
    
    # Post-process the output image: denormalize and clamp
    output_image = ((output_image + 1.0) / 2.0).clamp(0.0, 1.0)  # [-1, 1] to [0, 1]
    
    # Remove batch dimension, move to CPU, and save
    output_image_pil = to_pil_image(output_image.squeeze(0).cpu())
    output_image_pil.save(args.output_path)
    
    print(f"Generated image saved to: {args.output_path}")

if __name__ == '__main__':
    main()
