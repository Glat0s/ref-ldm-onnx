import tkinter as tk
from tkinter import filedialog, messagebox, ttk
from PIL import Image, ImageTk, ImageOps, ImageDraw
from contextlib import nullcontext
import os
import threading
import sys
from pathlib import Path
import argparse # For Namespace
import traceback
import math # For hypot

# --- Backend K/V Extraction Logic (Assume this is the same as provided previously) ---
try:
    import torch
    import torch.nn.functional as F
    from omegaconf import OmegaConf
    import numpy as np
    from ldm.util import instantiate_from_config
    from ldm.models.diffusion.ddpm import LatentDiffusion
    from ldm.modules.diffusionmodules.openaimodel import QKVAttentionLegacy, UNetModel
    import ldm.cache_kv as cache_kv_module
except ImportError as e:
    messagebox.showerror("Import Error", f"Failed to import necessary libraries: {e}")
    sys.exit(1)

DEFAULT_MODEL_CONFIG_PATH = "configs/refldm.yaml"
DEFAULT_MODEL_CKPT_PATH = "ckpts/refldm.ckpt"
DEFAULT_VAE_CKPT_PATH = "ckpts/vqgan.ckpt"
DEFAULT_IMAGE_SIZE = 512

def crop_pil_image_from_rect(pil_image, crop_rect):
    return pil_image.crop(crop_rect)

def default_center_square_crop_rect(pil_image_size):
    width, height = pil_image_size
    short_side = min(width, height)
    left = (width - short_side) / 2
    top = (height - short_side) / 2
    right = (width + short_side) / 2
    bottom = (height + short_side) / 2
    return (int(left), int(top), int(right), int(bottom))

def read_and_normalize_image_pt_for_kv(pil_image_square_cropped, resize_to=(512, 512)):
    image = pil_image_square_cropped.convert("RGB")
    if image.size != resize_to:
        image = image.resize(resize_to, Image.Resampling.LANCZOS)
    img_np = np.array(image)
    img_np = img_np.astype(np.float32)
    img_tensor = torch.from_numpy(img_np).permute(2, 0, 1)
    image_tensor_norm = img_tensor / 127.5 - 1.0
    return image_tensor_norm.unsqueeze(0)

def extract_kv_core(gui_args, log_callback):
    # This function remains the same as the one provided in the previous interactive crop response
    # It correctly uses item_data['crop_rect'] or defaults to center cropping.
    try:
        log_callback("Loading ReF-LDM model configuration...")
        model_config_full = OmegaConf.load(gui_args.model_config_path)
        if gui_args.vae_ckpt_path:
            model_config_full.model.params.first_stage_config.params.ckpt_path = gui_args.vae_ckpt_path
        
        keys_to_pop = ['ckpt_path', 'perceptual_loss_config', 'val_loss_run_ddim_steps',
                       'val_loss_run_ddim_cfg_scale', 'val_loss_run_ddim_cfg_key', 'scheduler_config']
        for k in keys_to_pop: model_config_full.model.params.pop(k, None)

        log_callback("Instantiating full ReF-LDM model (PyTorch)...")
        model: LatentDiffusion = instantiate_from_config(model_config_full.model)
        
        log_callback(f"Loading ReF-LDM UNet weights from: {gui_args.model_ckpt_path}")
        ldm_sd = torch.load(gui_args.model_ckpt_path, map_location='cpu', weights_only=False)
        if 'state_dict' in ldm_sd: ldm_sd = ldm_sd['state_dict']
        
        expected_keys = set(model.state_dict().keys())
        filtered_sd = {k: v for k, v in ldm_sd.items() if k in expected_keys}
        
        missing, unexpected = model.load_state_dict(filtered_sd, strict=False)
        log_callback(f"Model loaded. Missing: {len(missing)}, Unexpected: {len(unexpected)}")

        model.eval()
        model = model.cpu()
        unet_model: UNetModel = model.model.diffusion_model

        processed_ref_tensors = []
        log_callback(f"Processing {len(gui_args.selected_image_data)} selected reference images...")
        
        source_paths_meta = []

        for item_data in gui_args.selected_image_data:
            ref_path = item_data['path']
            user_crop_rect_orig_coords = item_data['crop_rect'] # In original image coordinates
            try:
                pil_orig = Image.open(ref_path).convert("RGB")
                
                if user_crop_rect_orig_coords:
                    pil_square_cropped = crop_pil_image_from_rect(pil_orig, user_crop_rect_orig_coords)
                else: # Default center crop
                    default_rect = default_center_square_crop_rect(pil_orig.size)
                    pil_square_cropped = crop_pil_image_from_rect(pil_orig, default_rect)

                norm_tensor = read_and_normalize_image_pt_for_kv(
                    pil_square_cropped,
                    resize_to=(gui_args.image_size, gui_args.image_size)
                ).cpu()
                processed_ref_tensors.append(norm_tensor)
                source_paths_meta.append(ref_path)
                log_callback(f"  Processed: {Path(ref_path).name}")
            except Exception as e:
                log_callback(f"  Error processing {Path(ref_path).name}: {e}")
                continue
        
        if not processed_ref_tensors:
            log_callback("Error: No reference images successfully processed.")
            return

        log_callback("Extracting K,V from reference image(s)...")
        dummy_timesteps = torch.zeros(1, device='cpu').long()
        
        cache_kv_module.mode = 'save'
        cache_kv_module.clear_cache()

        if unet_model.in_channels is None:
            log_callback("Error: UNetModel.in_channels is None.")
            return

        ema_ctx = (
            model.ema_scope("GUI KV Extraction")
            if getattr(gui_args, "use_ema", True) and getattr(model, "use_ema", False)
            else nullcontext()
        )
        with ema_ctx:
            for i, ref_tensor in enumerate(processed_ref_tensors):
                log_callback(f"  Extracting K/V from ref image {i+1}/{len(processed_ref_tensors)}...")
                with torch.no_grad():
                    latent_unscaled = model.encode_first_stage(ref_tensor)
                    latent_for_unet = latent_unscaled
                    
                    pad_ch = unet_model.in_channels - latent_for_unet.shape[1]
                    if pad_ch < 0:
                        log_callback(f"Error: Ref latent channels > UNet input channels")
                        return
                    elif pad_ch > 0:
                        latent_for_unet = F.pad(latent_for_unet, (0,0,0,0,0,pad_ch))
                    
                    is_ref_t = torch.tensor(True, device='cpu', dtype=torch.bool)
                    _ = unet_model(latent_for_unet, dummy_timesteps, context=None, is_ref=is_ref_t)
        
        extracted_kv = {}
        num_refs = len(processed_ref_tensors)

        for name, module in unet_model.named_modules():
            if isinstance(module, QKVAttentionLegacy):
                k_list = cache_kv_module.k.get(id(module), [])
                v_list = cache_kv_module.v.get(id(module), [])

                if k_list and v_list:
                    if gui_args.average_refs and num_refs > 1:
                        k_final = torch.mean(torch.stack(k_list), dim=0) * gui_args.reference_kv_scale_factor
                        v_final = torch.mean(torch.stack(v_list), dim=0) * gui_args.reference_kv_scale_factor
                    else:
                        k_cat = torch.cat(k_list, dim=-1) if not gui_args.average_refs and num_refs > 1 else k_list[0]
                        v_cat = torch.cat(v_list, dim=-1) if not gui_args.average_refs and num_refs > 1 else v_list[0]
                        k_final = k_cat.clone().detach() * gui_args.reference_kv_scale_factor
                        v_final = v_cat.clone().detach() * gui_args.reference_kv_scale_factor
                    extracted_kv[name] = {'k': k_final.cpu(), 'v': v_final.cpu()}

        cache_kv_module.clear_cache(); cache_kv_module.mode = None

        payload = {
            "kv_map": extracted_kv,
            "image_size_used": gui_args.image_size,
            "reference_kv_scale_factor": gui_args.reference_kv_scale_factor,
            "source_ref_images_paths": source_paths_meta,
            "source_ref_crop_rects": [item['crop_rect'] for item in gui_args.selected_image_data],
            "averaged_references": gui_args.average_refs
        }
        torch.save(payload, str(gui_args.output_kv_file_path))
        log_callback(f"Saved extracted K/V to: {gui_args.output_kv_file_path}")
        log_callback(f"  Layers with K/V: {len(extracted_kv)}")

    except Exception as e:
        tb_str = traceback.format_exc()
        log_callback(f"Error in K/V extraction: {e}\n{tb_str}")
        raise
# --- END Backend ---


class KVExtractorApp:
    def __init__(self, root_window):
        self.root = root_window
        self.root.title("ReF-LDM K/V Tensor Extractor with Interactive Crop")
        self.root.geometry("950x750")

        self.ref_images_folder_var = tk.StringVar()
        self.output_folder_var = tk.StringVar()
        self.output_filename_var = tk.StringVar(value="extracted_kv_ref.pt")
        self.average_refs_var = tk.BooleanVar(value=False)
        self.reference_kv_scale_factor_var = tk.DoubleVar(value=1.0)
        
        self.loaded_image_data = []
        
        self.current_pil_image_original = None
        self.current_pil_image_preview = None
        self.preview_image_tk = None
        self.crop_preview_tk = None
        
        self.preview_scale_factor = 1.0
        self.preview_offset_x = 0
        self.preview_offset_y = 0

        self.crop_rect_id = None
        self.crop_handles_ids = []
        self.current_crop_rect_preview_coords = None # (x1,y1,x2,y2) in preview canvas coords
        
        self.drag_start_x = None
        self.drag_start_y = None
        self.current_drag_handle = None
        self.is_moving_rect = False
        self.initial_rect_for_drag = None # Store rect state at start of drag for complex resizes

        main_frame = ttk.Frame(self.root, padding="10")
        main_frame.pack(expand=True, fill=tk.BOTH)

        controls_frame = ttk.LabelFrame(main_frame, text="Controls", padding="10")
        controls_frame.grid(row=0, column=0, padx=5, pady=5, sticky="ns")
        
        ttk.Label(controls_frame, text="Reference Images Folder:").pack(anchor=tk.W, pady=(0,2))
        ref_folder_frame = ttk.Frame(controls_frame)
        ref_folder_frame.pack(fill=tk.X)
        self.ref_folder_entry = ttk.Entry(ref_folder_frame, textvariable=self.ref_images_folder_var, width=30, state="readonly")
        self.ref_folder_entry.pack(side=tk.LEFT, expand=True, fill=tk.X)
        ttk.Button(ref_folder_frame, text="Browse...", command=self.browse_ref_folder).pack(side=tk.LEFT, padx=(5,0))
        ttk.Button(controls_frame, text="Load Images from Folder", command=self.load_images_from_folder).pack(fill=tk.X, pady=5)

        ttk.Label(controls_frame, text="Select Reference Images:").pack(anchor=tk.W, pady=(5,2))
        self.image_listbox = tk.Listbox(controls_frame, selectmode=tk.EXTENDED, height=10, exportselection=False)
        self.image_listbox.pack(fill=tk.BOTH, expand=True)
        self.image_listbox.bind('<<ListboxSelect>>', self.on_image_select_listbox_event)

        crop_info_frame = ttk.LabelFrame(controls_frame, text="Crop Info (Original Coords)", padding="5")
        crop_info_frame.pack(fill=tk.X, pady=5)
        self.crop_info_label_var = tk.StringVar(value="No crop defined")
        ttk.Label(crop_info_frame, textvariable=self.crop_info_label_var).pack(anchor=tk.W)
        ttk.Button(crop_info_frame, text="Reset Crop to Default", command=self.reset_crop_for_selected).pack(fill=tk.X, pady=(5,0))

        ttk.Checkbutton(controls_frame, text="Average K/V from multiple refs", variable=self.average_refs_var).pack(anchor=tk.W, pady=5)
        scale_frame = ttk.Frame(controls_frame)
        scale_frame.pack(fill=tk.X, pady=5)
        ttk.Label(scale_frame, text="K/V Scale Factor:").pack(side=tk.LEFT)
        self.scale_factor_spinbox = ttk.Spinbox(scale_frame, from_=0.1, to=100.0, increment=0.1, textvariable=self.reference_kv_scale_factor_var, width=5)
        self.scale_factor_spinbox.pack(side=tk.LEFT, padx=5)

        ttk.Label(controls_frame, text="Output Folder:").pack(anchor=tk.W, pady=(5,2))
        out_folder_frame = ttk.Frame(controls_frame)
        out_folder_frame.pack(fill=tk.X)
        self.output_folder_entry = ttk.Entry(out_folder_frame, textvariable=self.output_folder_var, width=30, state="readonly")
        self.output_folder_entry.pack(side=tk.LEFT, expand=True, fill=tk.X)
        ttk.Button(out_folder_frame, text="Browse...", command=self.browse_output_folder).pack(side=tk.LEFT, padx=(5,0))

        ttk.Label(controls_frame, text="Output Filename (.pt):").pack(anchor=tk.W, pady=(5,2))
        self.output_filename_entry = ttk.Entry(controls_frame, textvariable=self.output_filename_var, width=30)
        self.output_filename_entry.pack(fill=tk.X)

        self.export_button = ttk.Button(controls_frame, text="Extract K/V Tensors", command=self.start_extraction)
        self.export_button.pack(fill=tk.X, pady=(10,0))

        preview_frame_container = ttk.Frame(main_frame)
        preview_frame_container.grid(row=0, column=1, padx=5, pady=5, sticky="nsew")
        main_frame.columnconfigure(1, weight=1)
        main_frame.rowconfigure(0, weight=1)

        interactive_preview_frame = ttk.LabelFrame(preview_frame_container, text="Interactive Crop Preview (Define Square Region)", padding="5")
        interactive_preview_frame.pack(fill=tk.BOTH, expand=True, pady=(0,5))
        self.interactive_canvas = tk.Canvas(interactive_preview_frame, bg="lightgrey")
        self.interactive_canvas.pack(fill=tk.BOTH, expand=True)
        self.interactive_canvas.bind("<Configure>", self.on_canvas_resize)
        self.interactive_canvas.bind("<ButtonPress-1>", self.on_mouse_press)
        self.interactive_canvas.bind("<B1-Motion>", self.on_mouse_drag)
        self.interactive_canvas.bind("<ButtonRelease-1>", self.on_mouse_release)
        
        final_crop_preview_frame = ttk.LabelFrame(preview_frame_container, text="Final 512x512 Input Preview", padding="5")
        final_crop_preview_frame.pack(fill=tk.BOTH, expand=True, pady=(5,0), ipady=5)
        self.final_crop_canvas = tk.Canvas(final_crop_preview_frame, bg="darkgrey", width=256, height=256)
        self.final_crop_canvas.pack(pady=5)

        log_frame = ttk.LabelFrame(main_frame, text="Log", padding="10")
        log_frame.grid(row=1, column=0, columnspan=2, padx=5, pady=5, sticky="ewns")
        self.log_text = tk.Text(log_frame, height=8, width=80, wrap=tk.WORD)
        self.log_text.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        log_scrollbar = ttk.Scrollbar(log_frame, orient=tk.VERTICAL, command=self.log_text.yview)
        log_scrollbar.pack(side=tk.RIGHT, fill=tk.Y)
        self.log_text.config(yscrollcommand=log_scrollbar.set)
        self.stdout_redirector = StdoutRedirector(self.log_text, self.root)
        self.log("Instructions: \n1. Load images. \n2. Select an image. \n3. Click and drag on the 'Interactive Crop Preview' to define a square crop. \n4. Adjust crop by dragging the box or its corners/edges. \n5. Select output folder and filename. \n6. Click 'Extract K/V Tensors'.\n")

    def log(self, message): self.stdout_redirector.write(message + "\n")
    def browse_ref_folder(self):
        folder = filedialog.askdirectory()
        if folder: self.ref_images_folder_var.set(folder); self.load_images_from_folder()
    def browse_output_folder(self):
        folder = filedialog.askdirectory(); 
        if folder: self.output_folder_var.set(folder)

    def load_images_from_folder(self):
        folder_path = self.ref_images_folder_var.get()
        if not folder_path or not os.path.isdir(folder_path):
            messagebox.showerror("Error", "Select valid folder.")
            return
        self.image_listbox.delete(0, tk.END); self.loaded_image_data = []
        exts = ('.png', '.jpg', '.jpeg', '.bmp', '.webp')
        for item in sorted(os.listdir(folder_path)):
            if item.lower().endswith(exts):
                path = os.path.join(folder_path, item)
                self.loaded_image_data.append({'path': path, 'display_name': item, 'crop_rect': None})
                self.image_listbox.insert(tk.END, item)
        if self.loaded_image_data:
            self.log(f"Loaded {len(self.loaded_image_data)} images."); 
            if self.image_listbox.size() > 0:
                self.image_listbox.selection_set(0); 
                self.on_image_select_listbox_event(None)
        else: self.log("No images found.")

    def on_canvas_resize(self, event):
        if self.current_pil_image_original:
            self._display_image_on_interactive_canvas() 
            # Re-calculate preview coords from original if they exist
            idx = self._get_selected_item_data_idx()
            if idx != -1:
                item_data = self.loaded_image_data[idx]
                user_crop_orig_coords = item_data.get('crop_rect')
                if user_crop_orig_coords:
                    x1_o, y1_o, x2_o, y2_o = user_crop_orig_coords
                    self.current_crop_rect_preview_coords = (
                        int(x1_o * self.preview_scale_factor) + self.preview_offset_x,
                        int(y1_o * self.preview_scale_factor) + self.preview_offset_y,
                        int(x2_o * self.preview_scale_factor) + self.preview_offset_x,
                        int(y2_o * self.preview_scale_factor) + self.preview_offset_y
                    )
                else: # Default if no user crop stored
                    self._set_default_preview_crop()
            else: # No selection, or error
                 self._set_default_preview_crop()

            self._draw_crop_rect_and_handles() 
            self._update_final_crop_preview()

    def _display_image_on_interactive_canvas(self):
        if not self.current_pil_image_original: return
        canvas_width = self.interactive_canvas.winfo_width()
        canvas_height = self.interactive_canvas.winfo_height()
        if canvas_width <= 1 or canvas_height <= 1: return

        img_copy = self.current_pil_image_original.copy()
        img_w, img_h = img_copy.size
        scale_w = canvas_width / img_w
        scale_h = canvas_height / img_h
        self.preview_scale_factor = min(scale_w, scale_h)
        new_w = int(img_w * self.preview_scale_factor)
        new_h = int(img_h * self.preview_scale_factor)
        
        self.current_pil_image_preview = img_copy.resize((new_w, new_h), Image.Resampling.LANCZOS)
        self.preview_image_tk = ImageTk.PhotoImage(self.current_pil_image_preview)
        self.interactive_canvas.delete("image")
        self.preview_offset_x = (canvas_width - new_w) // 2
        self.preview_offset_y = (canvas_height - new_h) // 2
        self.interactive_canvas.create_image(self.preview_offset_x, self.preview_offset_y, 
                                             anchor=tk.NW, image=self.preview_image_tk, tags="image")

    def _set_default_preview_crop(self):
        """Sets a default square crop in the center of the preview image."""
        if self.current_pil_image_preview:
            pw, ph = self.current_pil_image_preview.size
            side = min(pw, ph) // 2 # Default size: 1/2 of shorter preview dimension
            cx, cy = pw // 2, ph // 2
            self.current_crop_rect_preview_coords = (
                cx - side//2 + self.preview_offset_x, cy - side//2 + self.preview_offset_y,
                cx + side//2 + self.preview_offset_x, cy + side//2 + self.preview_offset_y
            )
        else:
            self.current_crop_rect_preview_coords = None

    def on_image_select_listbox_event(self, event):
        sel_indices = self.image_listbox.curselection()
        if not sel_indices:
            self.interactive_canvas.delete("all"); self.final_crop_canvas.delete("all")
            self.current_pil_image_original = None; self.crop_rect_id = None
            self.crop_info_label_var.set("No crop defined")
            self.current_crop_rect_preview_coords = None
            return
        
        idx = sel_indices[0]
        item_data = self.loaded_image_data[idx]
        
        try:
            self.current_pil_image_original = Image.open(item_data['path']).convert("RGB")
            self._display_image_on_interactive_canvas() # This sets preview_scale_factor and offsets

            user_crop_orig_coords = item_data.get('crop_rect')
            if user_crop_orig_coords:
                x1_o, y1_o, x2_o, y2_o = user_crop_orig_coords
                self.current_crop_rect_preview_coords = (
                    int(x1_o * self.preview_scale_factor) + self.preview_offset_x,
                    int(y1_o * self.preview_scale_factor) + self.preview_offset_y,
                    int(x2_o * self.preview_scale_factor) + self.preview_offset_x,
                    int(y2_o * self.preview_scale_factor) + self.preview_offset_y
                )
            else:
                self._set_default_preview_crop() # Set a default if no user crop stored

            self._draw_crop_rect_and_handles()
            self._update_final_crop_preview()
            self._update_crop_info_label()

        except Exception as e:
            self.log(f"Error loading image: {e}"); traceback.print_exc()
            self.interactive_canvas.delete("all"); self.final_crop_canvas.delete("all")
            self.current_crop_rect_preview_coords = None


    def _get_selected_item_data_idx(self):
        sel_indices = self.image_listbox.curselection()
        if not sel_indices: return -1
        return sel_indices[0]

    def reset_crop_for_selected(self):
        idx = self._get_selected_item_data_idx()
        if idx != -1:
            self.loaded_image_data[idx]['crop_rect'] = None
            self.log(f"Crop reset to default for {self.loaded_image_data[idx]['display_name']}")
            self.on_image_select_listbox_event(None) # Refresh previews and info

    def _draw_crop_rect_and_handles(self):
        self.interactive_canvas.delete("crop_selection")
        self.crop_handles_ids = []
        if self.current_crop_rect_preview_coords:
            x1, y1, x2, y2 = self.current_crop_rect_preview_coords
            self.crop_rect_id = self.interactive_canvas.create_rectangle(
                x1, y1, x2, y2, outline="red", width=2, tags=("crop_selection", "rect")
            )
            hs = 6 # handle size
            coords_tags = [
                (x1, y1, "nw"), (x2, y1, "ne"), (x1, y2, "sw"), (x2, y2, "se"),
                ((x1+x2)/2, y1, "n"), ((x1+x2)/2, y2, "s"),
                (x1, (y1+y2)/2, "w"), (x2, (y1+y2)/2, "e")
            ]
            for hx, hy, tag in coords_tags:
                hid = self.interactive_canvas.create_rectangle(
                    hx-hs//2, hy-hs//2, hx+hs//2, hy+hs//2,
                    fill="red", outline="black", tags=(f"{tag}_handle", "crop_selection", "handle"))
                self.crop_handles_ids.append(hid)

    def _get_handle_at_pos(self, x, y):
        # Prioritize handles over the main rectangle for dragging
        for item_id in self.crop_handles_ids:
            x1, y1, x2, y2 = self.interactive_canvas.coords(item_id)
            if x1 <= x <= x2 and y1 <= y <= y2:
                tags = self.interactive_canvas.gettags(item_id)
                for tag in tags:
                    if tag.endswith("_handle"): return tag.split("_")[0]
        if self.crop_rect_id: # Check main rectangle last for 'move'
            x1, y1, x2, y2 = self.interactive_canvas.coords(self.crop_rect_id)
            if x1 < x < x2 and y1 < y < y2: # Ensure click is *inside*
                return "move"
        return None

    def on_mouse_press(self, event):
        if not self.current_pil_image_preview: return
        self.current_drag_handle = self._get_handle_at_pos(event.x, event.y)
        
        if self.current_drag_handle:
            self.drag_start_x = event.x
            self.drag_start_y = event.y
            self.is_moving_rect = (self.current_drag_handle == "move")
            if self.current_crop_rect_preview_coords: # Store initial state for resize
                 self.initial_rect_for_drag = self.current_crop_rect_preview_coords 
        else: # Clicked outside, start drawing new rect
            self.drag_start_x = max(self.preview_offset_x, min(event.x, self.preview_offset_x + self.current_pil_image_preview.width))
            self.drag_start_y = max(self.preview_offset_y, min(event.y, self.preview_offset_y + self.current_pil_image_preview.height))
            self.current_crop_rect_preview_coords = (self.drag_start_x, self.drag_start_y, self.drag_start_x, self.drag_start_y)
            self.initial_rect_for_drag = self.current_crop_rect_preview_coords
            self._draw_crop_rect_and_handles()
            self.is_moving_rect = False

    def on_mouse_drag(self, event):
        if self.drag_start_x is None or not self.current_pil_image_preview or not self.initial_rect_for_drag: return
        
        cur_x = max(self.preview_offset_x, min(event.x, self.preview_offset_x + self.current_pil_image_preview.width -1))
        cur_y = max(self.preview_offset_y, min(event.y, self.preview_offset_y + self.current_pil_image_preview.height -1))
        dx = cur_x - self.drag_start_x
        dy = cur_y - self.drag_start_y

        x1_orig, y1_orig, x2_orig, y2_orig = self.initial_rect_for_drag
        x1, y1, x2, y2 = x1_orig, y1_orig, x2_orig, y2_orig # Work with copies

        if self.current_drag_handle == "move":
            x1 += dx; y1 += dy; x2 += dx; y2 += dy
        elif self.current_drag_handle: # Resizing from a handle
            # Determine fixed point and moving point based on handle
            fixed_x, fixed_y = x1, y1 # Default for 'se'
            moving_x, moving_y = x2, y2

            if self.current_drag_handle == "nw": fixed_x, fixed_y, moving_x, moving_y = x2, y2, x1, y1
            elif self.current_drag_handle == "ne": fixed_x, fixed_y, moving_x, moving_y = x1, y2, x2, y1
            elif self.current_drag_handle == "sw": fixed_x, fixed_y, moving_x, moving_y = x2, y1, x1, y2
            # 'se' is default
            elif self.current_drag_handle == "n": fixed_x, fixed_y, moving_x, moving_y = (x1+x2)/2, y2, (x1+x2)/2, y1
            elif self.current_drag_handle == "s": fixed_x, fixed_y, moving_x, moving_y = (x1+x2)/2, y1, (x1+x2)/2, y2
            elif self.current_drag_handle == "w": fixed_x, fixed_y, moving_x, moving_y = x2, (y1+y2)/2, x1, (y1+y2)/2
            elif self.current_drag_handle == "e": fixed_x, fixed_y, moving_x, moving_y = x1, (y1+y2)/2, x2, (y1+y2)/2

            # Apply drag to the moving point based on initial rect + delta
            new_moving_x = self.initial_rect_for_drag[2 if self.current_drag_handle in ["ne", "e", "se"] else 0] + dx if 'e' in self.current_drag_handle or 'w' in self.current_drag_handle else self.initial_rect_for_drag[0 if self.current_drag_handle in ["nw","w","sw"] else 2] + dx
            new_moving_y = self.initial_rect_for_drag[3 if self.current_drag_handle in ["sw", "s", "se"] else 1] + dy if 's' in self.current_drag_handle or 'n' in self.current_drag_handle else self.initial_rect_for_drag[1 if self.current_drag_handle in ["nw","n","ne"] else 3] + dy


            if self.current_drag_handle == "nw": x1, y1 = new_moving_x, new_moving_y
            elif self.current_drag_handle == "ne": x2, y1 = new_moving_x, new_moving_y
            elif self.current_drag_handle == "sw": x1, y2 = new_moving_x, new_moving_y
            elif self.current_drag_handle == "se": x2, y2 = new_moving_x, new_moving_y
            elif self.current_drag_handle == "n": y1 = new_moving_y # x1, x2 unchanged from initial_rect_for_drag
            elif self.current_drag_handle == "s": y2 = new_moving_y
            elif self.current_drag_handle == "w": x1 = new_moving_x
            elif self.current_drag_handle == "e": x2 = new_moving_x
            
            # Make it square based on the change
            abs_w = abs(x2 - x1)
            abs_h = abs(y2 - y1)
            side = max(abs_w, abs_h) # Use the larger dimension caused by drag

            if self.current_drag_handle == "nw": x1, y1 = x2 - side, y2 - side
            elif self.current_drag_handle == "ne": x2, y1 = x1 + side, y2 - side
            elif self.current_drag_handle == "sw": x1, y2 = x2 - side, y1 + side
            elif self.current_drag_handle == "se": x2, y2 = x1 + side, y1 + side
            elif self.current_drag_handle == "n": center_x = (x1 + x2) / 2; x1, x2 = center_x - side / 2, center_x + side / 2; y1 = y2 - side
            elif self.current_drag_handle == "s": center_x = (x1 + x2) / 2; x1, x2 = center_x - side / 2, center_x + side / 2; y2 = y1 + side
            elif self.current_drag_handle == "w": center_y = (y1 + y2) / 2; y1, y2 = center_y - side / 2, center_y + side / 2; x1 = x2 - side
            elif self.current_drag_handle == "e": center_y = (y1 + y2) / 2; y1, y2 = center_y - side / 2, center_y + side / 2; x2 = x1 + side

        else: # Drawing new rectangle
            x1, y1 = self.drag_start_x, self.drag_start_y
            x2, y2 = cur_x, cur_y
            width = abs(x2 - x1); height = abs(y2 - y1)
            side = max(width, height)
            x2 = x1 + side if x2 > x1 else x1 - side
            y2 = y1 + side if y2 > y1 else y1 - side

        # Normalize: x1 < x2, y1 < y2
        final_x1, final_x2 = min(x1, x2), max(x1, x2)
        final_y1, final_y2 = min(y1, y2), max(y1, y2)

        # Clip to image boundaries on canvas
        max_x_bound = self.preview_offset_x + self.current_pil_image_preview.width
        max_y_bound = self.preview_offset_y + self.current_pil_image_preview.height
        final_x1 = max(self.preview_offset_x, min(final_x1, max_x_bound))
        final_y1 = max(self.preview_offset_y, min(final_y1, max_y_bound))
        final_x2 = max(self.preview_offset_x, min(final_x2, max_x_bound))
        final_y2 = max(self.preview_offset_y, min(final_y2, max_y_bound))

        self.current_crop_rect_preview_coords = (final_x1, final_y1, final_x2, final_y2)
        self._draw_crop_rect_and_handles()
        self._update_final_crop_preview()


    def on_mouse_release(self, event):
        if not self.current_pil_image_preview or not self.current_crop_rect_preview_coords:
            self.drag_start_x = self.drag_start_y = self.current_drag_handle = None
            self.is_moving_rect = False; self.initial_rect_for_drag = None
            return

        idx = self._get_selected_item_data_idx()
        if idx != -1:
            px1, py1, px2, py2 = self.current_crop_rect_preview_coords
            
            px1_img = px1 - self.preview_offset_x; py1_img = py1 - self.preview_offset_y
            px2_img = px2 - self.preview_offset_x; py2_img = py2 - self.preview_offset_y

            if self.preview_scale_factor == 0: # Avoid division by zero if image wasn't loaded
                self.log("Error: Preview scale factor is zero. Cannot save crop.")
                self.drag_start_x = self.drag_start_y = self.current_drag_handle = None
                self.is_moving_rect = False; self.initial_rect_for_drag = None
                return

            ox1 = int(px1_img / self.preview_scale_factor); oy1 = int(py1_img / self.preview_scale_factor)
            ox2 = int(px2_img / self.preview_scale_factor); oy2 = int(py2_img / self.preview_scale_factor)
            
            orig_w, orig_h = self.current_pil_image_original.size
            ox1 = max(0, min(ox1, orig_w-1)); oy1 = max(0, min(oy1, orig_h-1))
            ox2 = max(0, min(ox2, orig_w));   oy2 = max(0, min(oy2, orig_h))

            if ox2 > ox1 and oy2 > oy1:
                self.loaded_image_data[idx]['crop_rect'] = (ox1, oy1, ox2, oy2)
                self.log(f"Set crop for {self.loaded_image_data[idx]['display_name']}")
                self._update_crop_info_label()
            else:
                self.log("Invalid crop (zero size). Not saved.")
                self.loaded_image_data[idx]['crop_rect'] = None
                self.current_crop_rect_preview_coords = None 
                self.on_image_select_listbox_event(None)

        self.drag_start_x = self.drag_start_y = self.current_drag_handle = None
        self.is_moving_rect = False; self.initial_rect_for_drag = None

    def _update_final_crop_preview(self):
        # Same as before
        if self.current_crop_rect_preview_coords and self.current_pil_image_preview:
            px1, py1, px2, py2 = self.current_crop_rect_preview_coords
            crop_x1_on_preview = max(0, int(px1 - self.preview_offset_x))
            crop_y1_on_preview = max(0, int(py1 - self.preview_offset_y))
            crop_x2_on_preview = min(self.current_pil_image_preview.width, int(px2 - self.preview_offset_x))
            crop_y2_on_preview = min(self.current_pil_image_preview.height, int(py2 - self.preview_offset_y))

            if crop_x2_on_preview > crop_x1_on_preview and crop_y2_on_preview > crop_y1_on_preview:
                cropped_from_preview = self.current_pil_image_preview.crop((
                    crop_x1_on_preview, crop_y1_on_preview, 
                    crop_x2_on_preview, crop_y2_on_preview
                ))
                final_preview_img = cropped_from_preview.resize((256, 256), Image.Resampling.LANCZOS)
                self.crop_preview_tk = ImageTk.PhotoImage(final_preview_img)
                self.final_crop_canvas.delete("all")
                self.final_crop_canvas.create_image(128, 128, anchor=tk.CENTER, image=self.crop_preview_tk)
            else: self.final_crop_canvas.delete("all")
        else: self.final_crop_canvas.delete("all")

    def _update_crop_info_label(self):
        idx = self._get_selected_item_data_idx()
        if idx != -1 and self.loaded_image_data[idx].get('crop_rect'):
            self.crop_info_label_var.set(f"Crop: {self.loaded_image_data[idx]['crop_rect']}")
        else: self.crop_info_label_var.set("No user crop (uses default center)")

    def validate_inputs(self): # Same as before
        sel_indices = self.image_listbox.curselection()
        if not sel_indices: messagebox.showerror("Error", "Select at least one image."); return False
        if not self.output_folder_var.get() or not Path(self.output_folder_var.get()).is_dir():
            messagebox.showerror("Error", "Select valid Output Folder."); return False
        out_fn = self.output_filename_var.get().strip()
        if not out_fn or not out_fn.endswith(".pt"):
            messagebox.showerror("Error", "Output filename must end with .pt"); return False
        sdir = Path(__file__).resolve().parent
        req_files = {"Cfg": sdir/DEFAULT_MODEL_CONFIG_PATH, "Model": sdir/DEFAULT_MODEL_CKPT_PATH, "VAE": sdir/DEFAULT_VAE_CKPT_PATH}
        for name, p in req_files.items():
            if not p.exists(): messagebox.showerror("File Missing", f"{name} not found: {p}"); return False
        return True

    def start_extraction(self): # Same as before
        if not self.validate_inputs(): return
        self.export_button.config(state=tk.DISABLED); self.log_text.delete(1.0, tk.END)
        self.log("Starting K/V tensor extraction...\n")
        
        sel_indices = self.image_listbox.curselection()
        img_data_proc = [self.loaded_image_data[i] for i in sel_indices]

        gui_args = argparse.Namespace()
        sdir = Path(__file__).resolve().parent
        gui_args.model_config_path = str(sdir/DEFAULT_MODEL_CONFIG_PATH)
        gui_args.model_ckpt_path = str(sdir/DEFAULT_MODEL_CKPT_PATH)
        gui_args.vae_ckpt_path = str(sdir/DEFAULT_VAE_CKPT_PATH)
        gui_args.image_size = DEFAULT_IMAGE_SIZE
        gui_args.selected_image_data = img_data_proc
        gui_args.output_kv_file_path = str(Path(self.output_folder_var.get()) / self.output_filename_var.get().strip())
        gui_args.reference_kv_scale_factor = self.reference_kv_scale_factor_var.get()
        gui_args.average_refs = self.average_refs_var.get()

        self.log(f"Images to process: {len(img_data_proc)}")
        for item in img_data_proc: self.log(f"  - {Path(item['path']).name}, Crop: {item['crop_rect'] if item['crop_rect'] else 'Default Center'}")
        self.log(f"Output: {gui_args.output_kv_file_path}, Avg: {gui_args.average_refs}, Scale: {gui_args.reference_kv_scale_factor}\n---")
        
        threading.Thread(target=self.run_extraction_thread, args=(gui_args,)).start()

    def run_extraction_thread(self, gui_args_ns): # Same as before
        sys.stdout = self.stdout_redirector; sys.stderr = self.stdout_redirector
        try:
            extract_kv_core(gui_args_ns, self.log)
            self.log("\nK/V extraction completed successfully!")
            self.root.after(0, lambda: messagebox.showinfo("Success", "K/V Tensors extracted!"))
        except Exception as e:
            tb_str = traceback.format_exc()
            self.log(f"\nK/V extraction FAILED.\n{tb_str}")
            self.root.after(0, lambda: messagebox.showerror("Error", f"Extraction error: {e}"))
        finally:
            sys.stdout = sys.__stdout__; sys.stderr = sys.__stderr__
            self.root.after(0, lambda: self.export_button.config(state=tk.NORMAL))

class StdoutRedirector:
    def __init__(self, text_widget, root_window):
        self.text_widget = text_widget
        self.root_window = root_window
    def write(self, string_val): self.root_window.after(0, self._insert_text, string_val)
    def _insert_text(self, string_val): self.text_widget.insert(tk.END, string_val); self.text_widget.see(tk.END)
    def flush(self): pass

if __name__ == "__main__":
    root = tk.Tk()
    app = KVExtractorApp(root)
    root.mainloop()