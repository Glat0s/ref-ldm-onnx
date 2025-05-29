import argparse
import os
from pathlib import Path
import random

import torch
import torch.nn.functional as F
from omegaconf import OmegaConf
from PIL import Image
import numpy as np

from ldm.util import instantiate_from_config
from ldm.models.diffusion.ddpm import LatentDiffusion
from ldm.models.autoencoder import VQModelInterface
import ldm.cache_kv as cache_kv_module

# --- Helper Functions (from export_onnx2.py and export_vae_onnx.py) ---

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

# --- Main Export Function ---

def export_all_ref_ldm_to_onnx(args):
    print("Loading ReF-LDM model configuration...")
    model_config_full = OmegaConf.load(args.model_config_path)

    # Configure VAE checkpoint path within the main model config
    model_config_full.model.params.first_stage_config.params.ckpt_path = args.vae_ckpt_path

    keys_to_pop_from_ldm_params = [
        'ckpt_path', 'perceptual_loss_config', 'val_loss_run_ddim_steps',
        'val_loss_run_ddim_cfg_scale', 'val_loss_run_ddim_cfg_key', 'scheduler_config'
    ]
    for k_to_pop in keys_to_pop_from_ldm_params:
        model_config_full.model.params.pop(k_to_pop, None)

    print("Instantiating full ReF-LDM model...")
    # This will instantiate LatentDiffusion, which in turn instantiates VQModelInterface (VAE)
    # The VQModelInterface should load its own checkpoint (args.vae_ckpt_path) here.
    model: LatentDiffusion = instantiate_from_config(model_config_full.model)

    print(f"Loading ReF-LDM UNet (and scale_factor) weights from: {args.model_ckpt_path}")
    # This loads weights for the UNet and other LatentDiffusion parts, including `scale_factor`.
    # VAE weights should have been loaded during its instantiation via its own ckpt_path.
    ldm_state_dict = torch.load(args.model_ckpt_path, map_location='cpu', weights_only=False)
    if 'state_dict' in ldm_state_dict:
        ldm_state_dict = ldm_state_dict['state_dict']

    # Filter LDM state dict to only keys present in the current model structure
    expected_ldm_keys = set(model.state_dict().keys())
    # We specifically exclude first_stage_model keys from the LDM checkpoint if they exist,
    # as VAE should rely solely on its own checkpoint.
    filtered_ldm_state_dict = {
        k: v for k, v in ldm_state_dict.items()
        if k in expected_ldm_keys and not k.startswith("first_stage_model.")
    }

    # Load the filtered state dict. This should primarily load UNet weights and scale_factor.
    missing, unexpected = model.load_state_dict(filtered_ldm_state_dict, strict=False)
    print(f"ReF-LDM UNet weights loaded. Missing UNet keys: {len(missing)}, Unexpected UNet keys (ignored): {len(unexpected)}")
    if missing:
         print(f"INFO: Missing LDM/UNet keys: {missing[:15]}...")
    if unexpected: # Should be few/none if VAE keys were filtered out
        print(f"INFO: Ignored unexpected LDM/UNet keys: {unexpected[:5]}...")

    model.eval()
    model = model.cpu()

    vae: VQModelInterface = model.first_stage_model
    scale_factor_val = model.scale_factor
    print(f"Using VAE from first_stage_model and scale_factor: {scale_factor_val}")

    # --- VAE Encoder Export ---
    print("\n--- Exporting VAE Encoder ---")
    image_h_orig = model_config_full.model.params.first_stage_config.params.ddconfig.resolution
    image_w_orig = image_h_orig
    dummy_image_input_encoder = read_and_normalize_image_onnx(
        Image.new("RGB", (image_w_orig, image_h_orig), color="blue"),
        resize=(image_w_orig, image_h_orig)
    ).cpu()
    print(f"VAE Encoder input shape (dummy): {dummy_image_input_encoder.shape}")

    vae_encoder_wrapper = VAEEncoderONNXWrapper(vae).eval().cpu()
    output_encoder_path = Path(args.output_path_vae_encoder)
    output_encoder_path.parent.mkdir(parents=True, exist_ok=True)

    dynamic_axes_encoder = {
        'image_input': {0: 'batch_size', 2: 'height', 3: 'width'},
        'latent_pre_quant_unscaled': {0: 'batch_size', 2: 'latent_height', 3: 'latent_width'}
    } if args.dynamic_batch else {
        'image_input': {2: 'height', 3: 'width'},
        'latent_pre_quant_unscaled': {2: 'latent_height', 3: 'latent_width'}
    }

    try:
        torch.onnx.export(
            vae_encoder_wrapper, dummy_image_input_encoder, str(output_encoder_path),
            export_params=True, opset_version=args.opset_version, do_constant_folding=True,
            input_names=['image_input'], output_names=['latent_pre_quant_unscaled'],
            dynamic_axes=dynamic_axes_encoder
        )
        print(f"VAE Encoder ONNX export successful: {output_encoder_path}")
    except Exception as e:
        print(f"VAE Encoder ONNX export FAILED: {e}")
        traceback.print_exc()

    # --- VAE Decoder Export ---
    print("\n--- Exporting VAE Decoder ---")
    latent_H_for_unet, latent_W_for_unet = args.image_size // 8, args.image_size // 8
    vae_embed_dim = model_config_full.model.params.first_stage_config.params.embed_dim
    dummy_scaled_latent_input_decoder = torch.randn(1, vae_embed_dim, latent_H_for_unet, latent_W_for_unet).cpu()
    print(f"VAE Decoder input shape (dummy scaled_latent): {dummy_scaled_latent_input_decoder.shape}")

    vae_decoder_wrapper = VAEDecoderONNXWrapper(vae, scale_factor_val).eval().cpu()
    output_decoder_path = Path(args.output_path_vae_decoder)
    output_decoder_path.parent.mkdir(parents=True, exist_ok=True)

    dynamic_axes_decoder = {
        'scaled_latent_input': {0: 'batch_size', 2: 'latent_height', 3: 'latent_width'},
        'image_output': {0: 'batch_size', 2: 'output_height', 3: 'output_width'}
    } if args.dynamic_batch else {
        'scaled_latent_input': {2: 'latent_height', 3: 'latent_width'},
        'image_output': {2: 'output_height', 3: 'output_width'}
    }

    try:
        torch.onnx.export(
            vae_decoder_wrapper, dummy_scaled_latent_input_decoder, str(output_decoder_path),
            export_params=True, opset_version=args.opset_version, do_constant_folding=True,
            input_names=['scaled_latent_input'], output_names=['image_output'],
            dynamic_axes=dynamic_axes_decoder
        )
        print(f"VAE Decoder ONNX export successful: {output_decoder_path}")
    except Exception as e:
        print(f"VAE Decoder ONNX export FAILED: {e}")
        traceback.print_exc()

    # --- UNet Export ---
    print("\n--- Exporting UNet ---")
    unet_in_channels = model.model.diffusion_model.in_channels
    unet_out_channels = model.model.diffusion_model.out_channels
    print(f"Target image size for UNet processing: {args.image_size}")
    print(f"UNet input latent H/W: {latent_H_for_unet}/{latent_W_for_unet}")
    print(f"VAE latent channels (embed_dim for VQModelInterface): {vae_embed_dim}") # This should be `z_channels` from VAE's ddconfig
    # Correct VAE latent channels from ddconfig
    vae_actual_latent_channels = model_config_full.model.params.first_stage_config.params.ddconfig.z_channels
    print(f"VAE actual latent channels (from VAE ddconfig.z_channels): {vae_actual_latent_channels}")
    print(f"UNet in_channels: {unet_in_channels}, out_channels: {unet_out_channels}")


    dummy_lq_pil = Image.new("RGB", (args.image_size, args.image_size), color="gray")
    dummy_lq_norm = read_and_normalize_image_onnx(dummy_lq_pil, resize=(args.image_size, args.image_size)).cpu()

    num_real_refs_to_use = args.num_refs_for_export
    real_refs_norm_list = []

    if num_real_refs_to_use > 0:
        if not args.ref_images_folder or not Path(args.ref_images_folder).is_dir():
            raise ValueError("--ref_images_folder must be a valid directory when num_refs_for_export > 0.")

        ref_folder = Path(args.ref_images_folder)
        print(f"Loading {num_real_refs_to_use} reference image(s) from: {ref_folder} for UNet K,V cache.")

        image_extensions = ['*.png', '*.jpg', '*.jpeg', '*.bmp', '*.PNG', '*.JPG', '*.JPEG', '*.BMP']
        all_ref_paths = []
        for ext in image_extensions:
            all_ref_paths.extend(list(ref_folder.glob(ext)))

        if len(all_ref_paths) < num_real_refs_to_use:
            raise ValueError(f"Not enough images in {ref_folder} (found {len(all_ref_paths)}) to satisfy num_refs_for_export={num_real_refs_to_use}.")

        selected_ref_paths = random.sample(all_ref_paths, num_real_refs_to_use)
        print(f"Selected reference images for UNet export: {[p.name for p in selected_ref_paths]}")

        for ref_path in selected_ref_paths:
            ref_pil = Image.open(ref_path)
            real_refs_norm_list.append(read_and_normalize_image_onnx(ref_pil, resize=(args.image_size, args.image_size)).cpu())

        # Concatenate along width dimension for VAE processing, matching `inference.py`
        real_refs_cat_norm = torch.cat(real_refs_norm_list, dim=-1)
    else:
        print("num_refs_for_export is 0. No real reference images will be used for K,V cache.")
        # Create a placeholder that VAE can process, but won't be used meaningfully if num_refs_for_export is 0.
        # The dim=-1 concat needs at least one image. If using 0 refs, this path won't be hit for cache pop.
        # So, real_refs_cat_norm can be a dummy for the VAE call if it happens,
        # but more importantly, the cache population loop won't run.
        real_refs_cat_norm = torch.zeros(1, 3, args.image_size, args.image_size * 1, device='cpu')

    dummy_timesteps = torch.randint(0, model.num_timesteps, (1,), device='cpu').long() # Batch size 1
    dummy_noisy_latent = torch.randn(1, unet_out_channels, latent_H_for_unet, latent_W_for_unet, device='cpu')

    if model.use_cache_kv and num_real_refs_to_use > 0:
        print(f"Pre-populating K,V cache with {num_real_refs_to_use} real reference image(s)...")
        with torch.no_grad():
            # This uses model.first_stage_model.encode() internally. Output is UNscaled.
            c_ref_latent_cat_unscaled = model.encode_first_stage(real_refs_cat_norm)
            # Expected shape: [batch_size, vae_actual_latent_channels, latent_H_for_unet, latent_W_for_unet * num_real_refs_to_use]

        cache_kv_module.mode = 'save'
        cache_kv_module.clear_cache()

        # Latent width for a single reference image's latent representation
        single_ref_latent_width_dim = latent_W_for_unet

        # Split the concatenated unscaled reference latents
        # Latent shape per ref: [batch_size, vae_actual_latent_channels, latent_H_for_unet, single_ref_latent_width_dim]
        latent_refs_list_unscaled = list(c_ref_latent_cat_unscaled.split(single_ref_latent_width_dim, dim=-1))

        # Channel dimension for reference latents when passed to UNet's cache-populating pass (is_ref=True)
        # This should match the UNet's total input channels.
        xc_channel_dim_for_ref_padding = unet_in_channels

        for i, ref_latent_single_unscaled in enumerate(latent_refs_list_unscaled):
            print(f"  Processing ref {i+1}/{num_real_refs_to_use} for cache: original unscaled shape {ref_latent_single_unscaled.shape}")

            # Padding logic from export_onnx2.py
            pad_channels = xc_channel_dim_for_ref_padding - ref_latent_single_unscaled.shape[1]
            if pad_channels < 0:
                raise ValueError(f"Reference latent channel {ref_latent_single_unscaled.shape[1]} > target UNet input channel for ref processing {xc_channel_dim_for_ref_padding}")

            ref_latent_padded_unscaled = F.pad(ref_latent_single_unscaled, (0, 0, 0, 0, 0, pad_channels))

            print(f"  Calling UNet with is_ref=True for ref {i+1}, padded shape for UNet call: {ref_latent_padded_unscaled.shape}")
            with torch.no_grad():
                 _ = model.model.diffusion_model( # This is the UNetModel (e.g. openaimodel.UNetModel)
                     ref_latent_padded_unscaled,
                     torch.zeros_like(dummy_timesteps), # Dummy timestep for ref processing
                     context=None, # No text context for ReF-LDM UNet usually
                     is_ref=True
                 )

        cache_kv_module.mode = 'use'
        print("K,V cache populated with real image data.")

    elif not model.use_cache_kv:
        print("model.use_cache_kv is False. K,V cache will not be populated.")
    else: # model.use_cache_kv is True, but num_refs_for_export is 0
        print("model.use_cache_kv is True, but num_refs_for_export is 0. Cache will be empty (or use previously set values if not cleared).")
        cache_kv_module.clear_cache() # Ensure it's empty
        cache_kv_module.mode = 'use'

    # Prepare LQ latent for UNet input
    with torch.no_grad():
        lq_latent_encoded_unscaled = model.encode_first_stage(dummy_lq_norm)
        lq_latent_scaled = model.get_first_stage_encoding(lq_latent_encoded_unscaled).cpu()

    expected_lq_latent_channels = unet_in_channels - unet_out_channels
    if lq_latent_scaled.shape[1] != expected_lq_latent_channels:
        print(f"Warning: Scaled LQ latent channels ({lq_latent_scaled.shape[1]}) for concat part differs from expected {expected_lq_latent_channels}.")
        if expected_lq_latent_channels == 0: # This case can happen if UNet in_channels == out_channels
             lq_latent_scaled = torch.empty(1, 0, latent_H_for_unet, latent_W_for_unet, device='cpu')
        elif expected_lq_latent_channels > 0:
             lq_latent_scaled = torch.zeros(1, expected_lq_latent_channels, latent_H_for_unet, latent_W_for_unet, device='cpu')
        else: # Should not happen
            raise ValueError(f"Cannot handle expected_lq_latent_channels = {expected_lq_latent_channels}")


    x_unet_input = torch.cat([dummy_noisy_latent, lq_latent_scaled], dim=1)

    if x_unet_input.shape[1] != unet_in_channels:
        raise ValueError(f"Final UNet input channel dimension mismatch. Expected {unet_in_channels}, got {x_unet_input.shape[1]}")

    # For UNet export, `context` and `y` (class_labels) are placeholders if not used.
    # `is_ref` is set to False for the actual denoising pass.
    unet_args_for_export = (
        x_unet_input,
        dummy_timesteps,
        None,  # context placeholder (e.g. for text embeddings, not used in base ReF-LDM UNet)
        None,  # y (class_labels) placeholder (not used in base ReF-LDM UNet)
        False  # is_ref flag, set to False for denoising pass
    )

    print(f"Input shapes to UNet for export: x={x_unet_input.shape}, timesteps={dummy_timesteps.shape}")

    output_unet_path = Path(args.output_path_unet)
    output_unet_path.parent.mkdir(parents=True, exist_ok=True)

    print(f"Exporting UNet to ONNX: {output_unet_path}")
    try:
        torch.onnx.export(
            model.model.diffusion_model, # This is the UNetModel instance
            unet_args_for_export,
            str(output_unet_path),
            export_params=True,
            opset_version=args.opset_version,
            do_constant_folding=True,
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
        import traceback
        traceback.print_exc()
        print("INFO: Exporting UNet with cache_kv can be tricky. If this failed, issues might be:")
        print("1. Global cache_kv not being handled correctly by the ONNX tracer.")
        print("2. Dynamic operations within attention based on num_refs if cache not properly baked.")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Export ReF-LDM's VAE and UNet to ONNX.")
    # Common arguments
    parser.add_argument('--model_config_path', type=str, required=True, help="Path to the ReF-LDM model config YAML.")
    parser.add_argument('--model_ckpt_path', type=str, required=True, help="Path to the ReF-LDM (UNet) model checkpoint.")
    parser.add_argument('--vae_ckpt_path', type=str, required=True, help="Path to the VQGAN (VAE/first_stage) checkpoint.")
    parser.add_argument('--image_size', type=int, default=512, help="Image size the model was trained on / expects for VAE and UNet processing.")
    parser.add_argument('--opset_version', type=int, default=14, help="ONNX opset version.")
    parser.add_argument('--dynamic_batch', action='store_true', help="Enable dynamic batch size, height, and width in ONNX models.")

    # VAE specific output paths
    parser.add_argument('--output_path_vae_encoder', type=str, default='models_onnx/ref_ldm_vae_encoder.onnx', help="Path to save VAE encoder ONNX.")
    parser.add_argument('--output_path_vae_decoder', type=str, default='models_onnx/ref_ldm_vae_decoder.onnx', help="Path to save VAE decoder ONNX.")

    # UNet specific output paths and ref image arguments
    parser.add_argument('--output_path_unet', type=str, default='models_onnx/ref_ldm_unet_refs.onnx', help="Path to save UNet ONNX model.")
    parser.add_argument('--num_refs_for_export', type=int, default=1, help="Number of real reference images for K,V cache. Set to 0 to skip K,V baking.")
    parser.add_argument('--ref_images_folder', type=str, default=None, help="Folder with reference images. Required if num_refs_for_export > 0.")

    cli_args = parser.parse_args()

    import traceback # For VAE export error printing

    # --- Path Validations (copied and adapted from individual scripts) ---
    if not os.path.exists(cli_args.model_config_path):
        raise FileNotFoundError(f"Model config not found: {cli_args.model_config_path}")

    if not os.path.exists(cli_args.model_ckpt_path):
        if cli_args.model_ckpt_path == 'refldm.ckpt' and os.path.exists('ckpts/refldm.ckpt'):
            print(f"Using default UNet checkpoint: ckpts/refldm.ckpt")
            cli_args.model_ckpt_path = 'ckpts/refldm.ckpt'
        else:
            raise FileNotFoundError(f"ReF-LDM UNet checkpoint not found: {cli_args.model_ckpt_path}")

    if not os.path.exists(cli_args.vae_ckpt_path):
        if cli_args.vae_ckpt_path == 'vqgan.ckpt' and os.path.exists('ckpts/vqgan.ckpt'):
            print(f"Using default VAE checkpoint: ckpts/vqgan.ckpt")
            cli_args.vae_ckpt_path = 'ckpts/vqgan.ckpt'
        else:
            raise FileNotFoundError(f"VQGAN (VAE) checkpoint not found: {cli_args.vae_ckpt_path}")

    if cli_args.num_refs_for_export < 0:
        raise ValueError("--num_refs_for_export must be non-negative.")
    if cli_args.num_refs_for_export > 0:
        if not cli_args.ref_images_folder:
            raise ValueError("--ref_images_folder is required when --num_refs_for_export > 0.")
        if not Path(cli_args.ref_images_folder).exists() or not Path(cli_args.ref_images_folder).is_dir():
            raise FileNotFoundError(f"Reference images folder not found or not a directory: {cli_args.ref_images_folder}")

    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(42)

    export_all_ref_ldm_to_onnx(cli_args)

    print("\n--- Script Finished ---")
    print(f"VAE Encoder ONNX: {cli_args.output_path_vae_encoder}")
    print(f"VAE Decoder ONNX: {cli_args.output_path_vae_decoder}")
    print(f"UNet ONNX: {cli_args.output_path_unet}")
    print("\n--- Usage Notes ---")
    print("  VAE Encoder:")
    print("    Input 'image_input': Batch x 3 x ImgHeight x ImgWidth (image normalized to [-1,1]).")
    print("    Output 'latent_pre_quant_unscaled': Batch x EmbDim x LatentH x LatentW (UNscaled).")
    print("  VAE Decoder:")
    print("    Input 'scaled_latent_input': Batch x EmbDim x LatentH x LatentW (SCALED by model.scale_factor).")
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
