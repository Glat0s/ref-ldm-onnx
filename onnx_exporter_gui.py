import sys
import os
from pathlib import Path

# Adjust sys.path if running as a bundled PyInstaller application
if getattr(sys, 'frozen', False) and hasattr(sys, '_MEIPASS'):
    # sys._MEIPASS is the path to the temporary folder where the app is unpacked
    sys.path.insert(0, sys._MEIPASS)
elif getattr(sys, 'frozen', False): # Fallback for some one-folder bundle cases
    sys.path.insert(0, os.path.dirname(sys.executable))
else: # Development mode
    # This ensures that when running as a .py script, it can find export_all_onnx if it's in the same dir
    sys.path.insert(0, str(Path(__file__).resolve().parent))

import tkinter as tk
from tkinter import filedialog, messagebox, ttk
import threading
import sys
import os
import argparse # For creating a Namespace object
from pathlib import Path
import traceback # To print exceptions in the GUI

# Assuming export_all_onnx.py is in the same directory or in PYTHONPATH
try:
    from export_all_onnx import export_all_ref_ldm_to_onnx # This should now work
except ImportError as e:
    # Show a more informative error if it still fails
    tb_str = traceback.format_exc()
    error_msg = (f"Could not import 'export_all_onnx.py'.\n"
                 f"Make sure it's correctly bundled or in your PYTHONPATH.\n"
                 f"Error: {e}\nTraceback:\n{tb_str}\n"
                 f"sys.path: {sys.path}")
    if 'messagebox' in globals(): # Check if tkinter is already imported enough
        messagebox.showerror("Import Error", error_msg)
    else:
        print(error_msg) # Fallback to console if messagebox isn't ready
    sys.exit(1)

# --- Constants based on your export script and README ---
DEFAULT_MODEL_CONFIG_PATH = "configs/refldm.yaml"
DEFAULT_MODEL_CKPT_PATH = "ckpts/refldm.ckpt"
DEFAULT_VAE_CKPT_PATH = "ckpts/vqgan.ckpt"
DEFAULT_IMAGE_SIZE = 512
DEFAULT_OPSET_VERSION = 14
DEFAULT_NUM_REFS_FOR_EXPORT = 1

# --- GUI Class ---

class OnnxExporterApp:
    def __init__(self, root_window):
        self.root = root_window
        self.root.title("ReF-LDM ONNX Exporter")
        self.root.geometry("700x550") # Adjusted size for more widgets

        # --- Variables ---
        self.ref_images_folder = tk.StringVar()
        self.unet_suffix = tk.StringVar()
        self.output_folder = tk.StringVar()
        self.num_refs_to_bake = tk.StringVar(value=str(DEFAULT_NUM_REFS_FOR_EXPORT))
        self.dynamic_batch = tk.BooleanVar(value=True)
        self.reference_kv_scale_factor = tk.IntVar(value=10) # Default value for the slider, now an integer

        # --- UI Elements ---
        main_frame = ttk.Frame(self.root, padding="10")
        main_frame.pack(expand=True, fill=tk.BOTH)

        # Reference Images Folder
        ttk.Label(main_frame, text="Reference Images Folder:").grid(row=0, column=0, sticky=tk.W, pady=2)
        self.ref_folder_entry = ttk.Entry(main_frame, textvariable=self.ref_images_folder, width=50, state="readonly")
        self.ref_folder_entry.grid(row=0, column=1, sticky=(tk.W, tk.E), pady=2, padx=5)
        ttk.Button(main_frame, text="Browse...", command=self.browse_ref_folder).grid(row=0, column=2, sticky=tk.E, pady=2)

        # UNet Model Name Suffix
        ttk.Label(main_frame, text="UNet Model Name Suffix:").grid(row=1, column=0, sticky=tk.W, pady=2)
        self.unet_suffix_entry = ttk.Entry(main_frame, textvariable=self.unet_suffix, width=50)
        self.unet_suffix_entry.grid(row=1, column=1, sticky=(tk.W, tk.E), pady=2, padx=5)
        ttk.Label(main_frame, text="(e.g., mymodel)").grid(row=1, column=2, sticky=tk.W, pady=2)


        # Output Models Folder
        ttk.Label(main_frame, text="Output Models Folder:").grid(row=2, column=0, sticky=tk.W, pady=2)
        self.output_folder_entry = ttk.Entry(main_frame, textvariable=self.output_folder, width=50, state="readonly")
        self.output_folder_entry.grid(row=2, column=1, sticky=(tk.W, tk.E), pady=2, padx=5)
        ttk.Button(main_frame, text="Browse...", command=self.browse_output_folder).grid(row=2, column=2, sticky=tk.E, pady=2)

        # Number of Reference Images to Bake
        ttk.Label(main_frame, text="Number of Refs to Bake (K,V):").grid(row=3, column=0, sticky=tk.W, pady=2)
        self.num_refs_entry = ttk.Entry(main_frame, textvariable=self.num_refs_to_bake, width=10)
        self.num_refs_entry.grid(row=3, column=1, sticky=tk.W, pady=2, padx=5)

        # Dynamic Batch Checkbox
        self.dynamic_batch_check = ttk.Checkbutton(main_frame, text="Enable Dynamic Batch Size", variable=self.dynamic_batch)
        self.dynamic_batch_check.grid(row=4, column=0, columnspan=2, sticky=tk.W, pady=5)

        # Reference Amplification Slider
        ttk.Label(main_frame, text="Reference Amplification (K,V Scale):").grid(row=5, column=0, sticky=tk.W, pady=2)
        # Do not link 'variable' directly to prevent intermediate float truncation in IntVar.
        # Manage updates through the 'command' callback.
        self.ref_amp_slider = ttk.Scale(main_frame, from_=1, to=49999,
                                        # variable=self.reference_kv_scale_factor, # Decoupled
                                        orient=tk.HORIZONTAL, length=200,
                                        command=self._on_ref_amp_slider_change)
        self.ref_amp_slider.grid(row=5, column=1, sticky=(tk.W, tk.E), pady=2, padx=5)
        self.ref_amp_slider.set(self.reference_kv_scale_factor.get()) # Initialize slider position
        
        self.ref_amp_entry = ttk.Entry(main_frame, textvariable=self.reference_kv_scale_factor, width=7)
        self.ref_amp_entry.grid(row=5, column=2, sticky=tk.W, pady=2, padx=2) # Re-add this line
        self.ref_amp_entry.bind("<Return>", self._on_ref_amp_entry_change)
        self.ref_amp_entry.bind("<FocusOut>", self._on_ref_amp_entry_change)

        # Export Button
        self.export_button = ttk.Button(main_frame, text="Export ONNX Models", command=self.start_export)
        self.export_button.grid(row=6, column=0, columnspan=3, pady=10)

        # Status/Log Area
        ttk.Label(main_frame, text="Log:").grid(row=7, column=0, sticky=tk.W, pady=2)
        self.log_text = tk.Text(main_frame, height=15, width=80, wrap=tk.WORD)
        self.log_text.grid(row=8, column=0, columnspan=3, sticky=(tk.W, tk.E, tk.N, tk.S), pady=5)
        log_scrollbar = ttk.Scrollbar(main_frame, orient=tk.VERTICAL, command=self.log_text.yview)
        log_scrollbar.grid(row=8, column=3, sticky=(tk.N, tk.S))
        self.log_text.config(yscrollcommand=log_scrollbar.set)

        main_frame.columnconfigure(1, weight=1)
        main_frame.rowconfigure(8, weight=1)

        # Redirect stdout
        self.stdout_redirector = StdoutRedirector(self.log_text)

    def log(self, message):
        self.log_text.insert(tk.END, message + "\n")
        self.log_text.see(tk.END)
        self.root.update_idletasks()

    def browse_ref_folder(self):
        folder = filedialog.askdirectory()
        if folder:
            self.ref_images_folder.set(folder)

    def browse_output_folder(self):
        folder = filedialog.askdirectory()
        if folder:
            self.output_folder.set(folder)

    def _on_ref_amp_slider_change(self, value_str):
        """Called when the reference amplification slider is moved."""
        # value_str is the float value from the slider as a string
        try:
            new_value_float = float(value_str)
            new_value_int = round(new_value_float)

            # Clamp to range
            min_val, max_val = 1, 49999 # Match slider's from_/to_
            if new_value_int < min_val: new_value_int = min_val
            if new_value_int > max_val: new_value_int = max_val

            # Update the IntVar (which updates the Entry) if it's different
            if self.reference_kv_scale_factor.get() != new_value_int:
                self.reference_kv_scale_factor.set(new_value_int)

            # Explicitly set the slider's position to the rounded integer.
            # This ensures the slider snaps and prevents re-triggering the command
            # if it's already at the target integer value (when rounded).
            current_slider_value_rounded = round(self.ref_amp_slider.get())
            if current_slider_value_rounded != new_value_int:
                 self.ref_amp_slider.set(new_value_int)
        except ValueError:
            current_int_val = self.reference_kv_scale_factor.get()
            self.ref_amp_slider.set(current_int_val) # Sync slider to the current valid IntVar value

    def _on_ref_amp_entry_change(self, event=None):
        """Called when the reference amplification entry is changed and loses focus or Enter is pressed."""
        try:
            entry_val_str = self.ref_amp_entry.get()
            new_value = int(entry_val_str)

            if new_value < 1:
                new_value = 1
            elif new_value > 49999:
                new_value = 49999
            
            self.reference_kv_scale_factor.set(new_value)
            # Manually update the slider's position since 'variable' is not linked.
            self.ref_amp_slider.set(new_value)
        except ValueError:
            # Invalid input (e.g., not an integer, or empty string), revert to the current valid value of the IntVar.
            current_val = self.reference_kv_scale_factor.get()
            self.reference_kv_scale_factor.set(current_val)
            self.ref_amp_slider.set(current_val) # Also sync slider
            
    def validate_inputs(self):
        if not self.ref_images_folder.get():
            messagebox.showerror("Error", "Please select a Reference Images Folder.")
            return False
        if not Path(self.ref_images_folder.get()).is_dir():
            messagebox.showerror("Error", "Reference Images Folder does not exist or is not a directory.")
            return False

        unet_suffix_val = self.unet_suffix.get().strip()
        if not unet_suffix_val:
            messagebox.showerror("Error", "Please enter a UNet Model Name Suffix.")
            return False
        if not unet_suffix_val.isalnum() and '_' not in unet_suffix_val and '-' not in unet_suffix_val :
            messagebox.showerror("Error", "UNet suffix should be alphanumeric (underscores/hyphens allowed). No spaces.")
            return False
        if ' ' in unet_suffix_val:
            messagebox.showerror("Error", "UNet suffix cannot contain spaces.")
            return False


        if not self.output_folder.get():
            messagebox.showerror("Error", "Please select an Output Models Folder.")
            return False

        try:
            num_refs = int(self.num_refs_to_bake.get())
            if num_refs < 0:
                raise ValueError
        except ValueError:
            messagebox.showerror("Error", "Number of Refs to Bake must be a non-negative integer.")
            return False
        
        # Check for critical files relative to the script's location
        # This assumes the GUI script is in the project root
        script_dir = Path(__file__).resolve().parent
        required_paths = {
            "Model Config": script_dir / DEFAULT_MODEL_CONFIG_PATH,
            "Model Checkpoint": script_dir / DEFAULT_MODEL_CKPT_PATH,
            "VAE Checkpoint": script_dir / DEFAULT_VAE_CKPT_PATH,
        }
        for name, path in required_paths.items():
            if not path.exists():
                messagebox.showerror("Error", f"{name} not found at expected location: {path}")
                return False
        return True

    def start_export(self):
        if not self.validate_inputs():
            return

        self.export_button.config(state=tk.DISABLED)
        self.log_text.delete(1.0, tk.END)
        self.log("Starting ONNX export process...")

        # Prepare arguments for export_all_ref_ldm_to_onnx
        output_base = Path(self.output_folder.get())
        unet_suffix_val = self.unet_suffix.get().strip()

        output_vae_base = output_base / "base-vae-models"
        output_unet_base = output_base / "reference-models"

        output_vae_base.mkdir(parents=True, exist_ok=True)
        output_unet_base.mkdir(parents=True, exist_ok=True)

        args = argparse.Namespace()
        
        # Determine paths relative to the script's current location
        # This is important if the script is bundled with PyInstaller
        if getattr(sys, 'frozen', False): # Running as a bundled exe
            application_path = Path(sys._MEIPASS)
        else: # Running as a .py script
            application_path = Path(__file__).resolve().parent

        args.model_config_path = str(application_path / DEFAULT_MODEL_CONFIG_PATH)
        args.model_ckpt_path = str(application_path / DEFAULT_MODEL_CKPT_PATH)
        args.vae_ckpt_path = str(application_path / DEFAULT_VAE_CKPT_PATH)
        
        args.image_size = DEFAULT_IMAGE_SIZE
        args.opset_version = DEFAULT_OPSET_VERSION
        args.dynamic_batch = self.dynamic_batch.get()
        
        args.output_path_vae_encoder = str(output_vae_base / "ref_ldm_vae_encoder.onnx")
        args.output_path_vae_decoder = str(output_vae_base / "ref_ldm_vae_decoder.onnx")
        args.output_path_unet = str(output_unet_base / f"ref_ldm_unet_{unet_suffix_val}.onnx")
        
        args.num_refs_for_export = int(self.num_refs_to_bake.get())
        args.ref_images_folder = self.ref_images_folder.get()
        args.reference_kv_scale_factor = self.reference_kv_scale_factor.get()

        # Run export in a separate thread
        self.export_thread = threading.Thread(target=self.run_export_thread, args=(args,))
        self.export_thread.start()

    def run_export_thread(self, args):
        original_stdout = sys.stdout
        original_stderr = sys.stderr
        sys.stdout = self.stdout_redirector
        sys.stderr = self.stdout_redirector # Redirect stderr to the same logger

        try:
            self.log(f"Using Model Config: {args.model_config_path}")
            self.log(f"Using Model Ckpt: {args.model_ckpt_path}")
            self.log(f"Using VAE Ckpt: {args.vae_ckpt_path}")
            self.log(f"Reference Images Folder: {args.ref_images_folder}")
            self.log(f"Number of Refs for K,V Cache: {args.num_refs_for_export}")
            self.log(f"UNet Output Path: {args.output_path_unet}")
            self.log(f"VAE Encoder Output Path: {args.output_path_vae_encoder}")
            self.log(f"VAE Decoder Output Path: {args.output_path_vae_decoder}")
            self.log(f"Dynamic Batch: {args.dynamic_batch}")
            self.log(f"Reference K,V Amplification: {args.reference_kv_scale_factor}")
            self.log("-" * 30)
            
            export_all_ref_ldm_to_onnx(args)
            self.log("\nONNX export process completed successfully!")
            messagebox.showinfo("Success", "ONNX models exported successfully!")
        except Exception as e:
            tb_str = traceback.format_exc()
            self.log(f"\nError during ONNX export: {e}\n{tb_str}")
            messagebox.showerror("Error", f"An error occurred during export: {e}")
        finally:
            sys.stdout = original_stdout # Restore stdout
            sys.stderr = original_stderr # Restore stderr
            self.export_button.config(state=tk.NORMAL)


class StdoutRedirector:
    def __init__(self, text_widget):
        self.text_widget = text_widget

    def write(self, string):
        self.text_widget.insert(tk.END, string)
        self.text_widget.see(tk.END)
        # self.text_widget.update_idletasks() # Not always safe from non-main thread
                                          # but for simple print usually ok.
                                          # For heavy logging, use a queue.

    def flush(self):
        # Required for stdout replacement
        pass


if __name__ == "__main__":
    root = tk.Tk()
    app = OnnxExporterApp(root)
    root.mainloop()