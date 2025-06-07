import subprocess
import re
import argparse
import os
import pandas as pd
from pathlib import Path
import json
import shutil

def find_trtexec_path():
    trt_path_env = os.getenv("TRTEXEC_PATH")
    if trt_path_env and os.path.exists(trt_path_env) and trt_path_env.lower().endswith("trtexec.exe"):
        print(f"Found trtexec via TRTEXEC_PATH: {trt_path_env}")
        return trt_path_env
    trtexec_in_path = shutil.which("trtexec")
    if trtexec_in_path:
        print(f"Found trtexec in PATH: {trtexec_in_path}")
        return trtexec_in_path
    if os.name == 'nt':
        program_files = os.getenv("ProgramFiles", "C:\\Program Files")
        possible_nvidia_base_paths = [
            Path(program_files) / "NVIDIA GPU Computing Toolkit" / "TensorRT",
            Path(program_files) / "NVIDIA Corporation" / "TensorRT",
            Path(program_files) / "NVIDIA" / "TensorRT",
        ]
        latest_found_trtexec = None
        highest_version_tuple = (0, 0, 0)
        for base_path in possible_nvidia_base_paths:
            if base_path.exists() and base_path.is_dir():
                for version_dir in base_path.iterdir():
                    if version_dir.is_dir():
                        version_match = re.match(r"^(v)?(\d+)\.(\d+)\.(\d+)(?:\.(.+))?$", version_dir.name, re.IGNORECASE)
                        if version_match:
                            try:
                                major, minor, patch = int(version_match.group(2)), int(version_match.group(3)), int(version_match.group(4))
                                current_version_tuple = (major, minor, patch)
                                potential_trtexec_path = version_dir / "bin" / "trtexec.exe"
                                if potential_trtexec_path.exists() and potential_trtexec_path.is_file():
                                    if current_version_tuple > highest_version_tuple:
                                        highest_version_tuple = current_version_tuple
                                        latest_found_trtexec = str(potential_trtexec_path)
                            except (ValueError, IndexError): continue
        if latest_found_trtexec:
            print(f"Found trtexec in a common NVIDIA Windows path: {latest_found_trtexec} (Version approx: {'.'.join(map(str,highest_version_tuple))})")
            return latest_found_trtexec
    print("Warning: trtexec.exe not found. Please check PATH, TRTEXEC_PATH, or use --trtexec_path.")
    return None

FALLBACK_PATTERNS = [
    re.compile(r".*\(builder\.cpp.* Running node (.*?) on.*fallback.*", re.IGNORECASE),
    re.compile(r".*could not find any IBuilderV2 layer to support node (.*?) type (.*?)$", re.IGNORECASE),
    re.compile(r".*ForeignNode\((.*?)\)", re.IGNORECASE),
    re.compile(r".*Error.*Node (.*?): Could not find any implementation for node.*", re.IGNORECASE),
    re.compile(r".*Warning.*Node (.*?)\((.*?)\): trivial an input or output of a foreign node.*", re.IGNORECASE),
    re.compile(r".*Warning: Pattern (.*) not found for node (.*?) of type (.*?), so falling back to IPluginV2.", re.IGNORECASE)
]
PROFILE_LINE_PATTERN = re.compile(r"^\s*(\S+.*?)\s+\((.*?)\)\s*([\d\.]+)\s*(ms|us|s)")
PROFILE_TABLE_START_PATTERN = re.compile(r"Name\s+\|\s+Time\(ms\)\s+\|\s+AvgTime\(ms\)")
PROFILE_TABLE_END_PATTERN = re.compile(r"^\s*Total DLA Time|^\s*Total Host Time|^\s*Total GPU Time")
PROFILE_LAYER_INFO_PATTERN = re.compile(r"^\s*([\w./\[\]\-:<>\s]+?)\s{2,}([\d\.]+)\s+([\d\.]+)\s+([\d\.]+)\s+([\d\.]+)\s+([\d\.]+)\s+([\d\.]+%)\s*$")

def parse_build_log(log_content):
    fallbacks, unsupported_ops, processed_lines = [], set(), set()
    for line_num, line in enumerate(log_content.splitlines()):
        if line_num in processed_lines: continue
        for pattern in FALLBACK_PATTERNS:
            match = pattern.search(line)
            if match:
                node_name, node_type = match.group(1).strip(), "Unknown (from pattern)"
                if len(match.groups()) > 1 and match.group(2) is not None: node_type = match.group(2).strip()
                elif "type" in pattern.pattern and len(match.groups()) > 2 and match.group(3) is not None: node_type = match.group(3).strip()
                if node_name.endswith("_trt"): node_name = node_name[:-4]
                fallbacks.append({"name": node_name, "type": node_type, "log_line": line.strip()})
                if node_type != "Unknown (from pattern)": unsupported_ops.add(node_type)
                processed_lines.add(line_num); break
    return fallbacks, list(unsupported_ops)

def parse_profile_log(log_content):
    layer_timings, in_profile_table, header_skipped = [], False, False
    for line in log_content.splitlines():
        if PROFILE_TABLE_START_PATTERN.search(line): in_profile_table, header_skipped = True, False; continue
        if in_profile_table and not header_skipped:
            if "----" in line: header_skipped = True; continue
        if PROFILE_TABLE_END_PATTERN.search(line) and in_profile_table: in_profile_table = False; continue
        if in_profile_table and header_skipped:
            match = PROFILE_LAYER_INFO_PATTERN.search(line)
            if match:
                layer_name_full, avg_time_ms_str = match.group(1).strip(), match.group(3)
                type_in_name_match = re.match(r"^(.*?) \((.*?)\)$", layer_name_full)
                layer_name, layer_type = (type_in_name_match.group(1), type_in_name_match.group(2)) if type_in_name_match else (layer_name_full, "N/A (from profile)")
                layer_timings.append({"name": layer_name, "type": layer_type, "avg_time_ms": float(avg_time_ms_str)})
    if not layer_timings and any(PROFILE_TABLE_START_PATTERN.search(l) for l in log_content.splitlines()):
        print("Warning: Structured profile table parsing failed or empty. Trying legacy pattern.")
        for line in log_content.splitlines(): # Legacy
            match = PROFILE_LINE_PATTERN.search(line)
            if match:
                layer_name_full, layer_type, time_val_str, time_unit = match.group(1).strip(), match.group(2).strip(), match.group(3), match.group(4).lower()
                time_val = float(time_val_str)
                if time_unit == "us": time_val /= 1000.0
                elif time_unit == "s": time_val *= 1000.0
                layer_timings.append({"name": layer_name_full, "type": layer_type, "avg_time_ms": time_val})
    df = pd.DataFrame(layer_timings)
    if not df.empty: df = df.sort_values(by="avg_time_ms", ascending=False)
    return df

def get_fixed_shapes_for_vae(onnx_model_path, image_size=512, latent_reduction_factor=8, vae_z_channels=8, batch_size=1):
    """Generates fixed minShapes, optShapes, maxShapes for VAE encoder/decoder."""
    model_name = Path(onnx_model_path).name.lower()
    shapes_list = []

    if "encoder" in model_name:
        input_name = "image_input" # From your export_all_onnx.py
        h, w = image_size, image_size
        c = 3 # RGB
        shape_str = f"{input_name}:{batch_size}x{c}x{h}x{w}"
        shapes_list.append(shape_str)
    elif "decoder" in model_name:
        input_name = "scaled_latent_input" # From your export_all_onnx.py
        lh, lw = image_size // latent_reduction_factor, image_size // latent_reduction_factor
        lc = vae_z_channels # From your VAE config
        shape_str = f"{input_name}:{batch_size}x{lc}x{lh}x{lw}"
        shapes_list.append(shape_str)
    else:
        print(f"Warning: Could not determine fixed shapes for non-VAE model: {model_name}")
        return ""

    if not shapes_list: return ""
    
    joined_shapes = ",".join(shapes_list)
    fixed_shape_flags = f" --minShapes={joined_shapes} --optShapes={joined_shapes} --maxShapes={joined_shapes}"
    print(f"Using fixed shapes for VAE model {model_name}:\n{fixed_shape_flags}")
    return fixed_shape_flags


def get_dynamic_shapes_for_unet(onnx_model_path, batch_size=1, opt_image_size=512, latent_reduction_factor=8):
    import onnx # Keep import local
    model = onnx.load(onnx_model_path)
    graph = model.graph
    min_shapes_list, opt_shapes_list, max_shapes_list = [], [], []

    opt_latent_h = opt_image_size // latent_reduction_factor
    opt_latent_w = opt_image_size // latent_reduction_factor
    opt_seq_len = opt_latent_h * opt_latent_w

    # More constrained ranges for initial testing
    min_latent_dim_test, max_latent_dim_test = opt_latent_h, opt_latent_h # Make latent H/W fixed to opt for now
    # min_latent_dim_test, max_latent_dim_test = 32, 128 # Original broader range

    min_batch_test, max_batch_test = batch_size, batch_size # Make batch fixed to opt for now
    # min_batch_test, max_batch_test = 1, max(1, batch_size * 2) # Original broader range

    # ***** Test with fixed seq_len first for K/V *****
    # This is the most critical change for the "insufficient memory" error
    test_kv_seq_len = opt_seq_len # Use opt_seq_len for min, opt, and max
    # test_kv_seq_len_min = min_latent_dim_test * min_latent_dim_test
    # test_kv_seq_len_max = max_latent_dim_test * max_latent_dim_test


    print(f"\n--- Inferring Dynamic Shapes for UNet: {onnx_model_path} ---")
    print(f"Using opt_batch_size: {batch_size}, opt_image_size: {opt_image_size} -> opt_latent_dims: {opt_latent_h}x{opt_latent_w}")
    print(f"DEBUG: For this test, min/max batch = {min_batch_test}/{max_batch_test}, min/max latent_dim = {min_latent_dim_test}/{max_latent_dim_test}")
    print(f"DEBUG: For K/V, using fixed seq_len {test_kv_seq_len} for min/opt/max in this test run.")


    for inp in graph.input:
        name = inp.name
        shape_from_onnx = [d.dim_value if d.HasField("dim_value") and d.dim_value > 0 else d.dim_param for d in inp.type.tensor_type.shape.dim]
        
        min_s, opt_s, max_s = [], [], []

        if name == 'x_noisy_plus_lq_latent':
            min_s = [min_batch_test, shape_from_onnx[1], min_latent_dim_test, min_latent_dim_test]
            opt_s = [batch_size, shape_from_onnx[1], opt_latent_h, opt_latent_w]
            max_s = [max_batch_test, shape_from_onnx[1], max_latent_dim_test, max_latent_dim_test]
        elif name == 'timesteps':
            min_s = [min_batch_test]
            opt_s = [batch_size]
            max_s = [max_batch_test]
        elif name == 'is_ref_flag_input' or name == 'use_reference_exclusive_path_globally_input':
            min_s, opt_s, max_s = [1], [1], [1]
        elif name.endswith("_k_ext") or name.endswith("_v_ext"):
            # Use the fixed test_kv_seq_len
            min_s = [min_batch_test, shape_from_onnx[1], shape_from_onnx[2], test_kv_seq_len]
            opt_s = [batch_size, shape_from_onnx[1], shape_from_onnx[2], test_kv_seq_len] # opt_seq_len is same as test_kv_seq_len here
            max_s = [max_batch_test, shape_from_onnx[1], shape_from_onnx[2], test_kv_seq_len]
        elif name == 'context_placeholder':
            min_s = [min_batch_test, 1, shape_from_onnx[2] if len(shape_from_onnx)>2 else 768]
            opt_s = [batch_size, 77, shape_from_onnx[2] if len(shape_from_onnx)>2 else 768]
            max_s = [max_batch_test, 154, shape_from_onnx[2] if len(shape_from_onnx)>2 else 768]
        elif name == 'class_labels_placeholder':
            min_s, opt_s, max_s = [min_batch_test], [batch_size], [max_batch_test]
        else:
            print(f"Warning: Input '{name}' (ONNX shape {shape_from_onnx}) not explicitly handled. Using generic fallback for dynamic shapes.")
            for i_dim, dim_val_or_param in enumerate(shape_from_onnx):
                is_dynamic = isinstance(dim_val_or_param, str) and dim_val_or_param
                fixed_dim_val = shape_from_onnx[i_dim] if isinstance(shape_from_onnx[i_dim], int) and shape_from_onnx[i_dim] > 0 else 1

                if is_dynamic:
                    if 'batch' in dim_val_or_param.lower():
                         min_s.append(min_batch_test); opt_s.append(batch_size); max_s.append(max_batch_test)
                    else:
                         min_s.append(1); opt_s.append(64); max_s.append(128) # Generic dynamic fallback
                else: # Static
                     min_s.append(fixed_dim_val); opt_s.append(fixed_dim_val); max_s.append(fixed_dim_val)
        
        if not all([min_s, opt_s, max_s]) or not all(d > 0 for d in min_s + opt_s + max_s):
            print(f"Error: Invalid shapes determined for UNet input '{name}'. Min: {min_s}, Opt: {opt_s}, Max: {max_s}. Skipping this input for shape flags.")
            continue

        min_shapes_list.append(f"{name}:{'x'.join(map(str,min_s))}")
        opt_shapes_list.append(f"{name}:{'x'.join(map(str,opt_s))}")
        max_shapes_list.append(f"{name}:{'x'.join(map(str,max_s))}")
    
    shapes_str = ""
    if min_shapes_list: shapes_str += f" --minShapes={','.join(min_shapes_list)}"
    if opt_shapes_list: shapes_str += f" --optShapes={','.join(opt_shapes_list)}"
    if max_shapes_list: shapes_str += f" --maxShapes={','.join(max_shapes_list)}"
    print(f"Suggested dynamic shape flags for UNet:\n{shapes_str}\n")
    return shapes_str


def run_trtexec(trtexec_path, onnx_path, engine_path, workspace_gb, precision, log_path, build_only=False, shape_flags=""):
    Path(log_path).parent.mkdir(parents=True, exist_ok=True)
    cmd_list = [
        trtexec_path,
        f"--onnx={onnx_path}",
        f"--memPoolSize=workspace:{workspace_gb*1024}M",
        "--verbose"
    ]
    if precision == "fp16": cmd_list.append("--fp16")
    elif precision == "int8": cmd_list.append("--int8")

    if build_only:
        cmd_list.append(f"--saveEngine={engine_path}")
        cmd_list.append("--skipInference")
        if shape_flags: cmd_list.extend(shape_flags.split())
        print(f"Building engine command: {' '.join(cmd_list)}")
    else: # Profiling
        if not os.path.exists(engine_path):
            print(f"Engine {engine_path} not found. Building first...")
            build_cmd_list_temp = [ trtexec_path, f"--onnx={onnx_path}", f"--memPoolSize=workspace:{workspace_gb*1024}M", "--verbose" ]
            if precision == "fp16": build_cmd_list_temp.append("--fp16")
            elif precision == "int8": build_cmd_list_temp.append("--int8")
            build_cmd_list_temp.extend([f"--saveEngine={engine_path}", "--skipInference"])
            if shape_flags: build_cmd_list_temp.extend(shape_flags.split())
            
            print(f"Temp build command: {' '.join(build_cmd_list_temp)}")
            build_log_path_temp = Path(log_path).parent / f"{Path(onnx_path).stem}_build_temp.log"
            with open(build_log_path_temp, "w", encoding="utf-8") as f_log_temp:
                try:
                    result_temp = subprocess.run(build_cmd_list_temp, capture_output=True, text=True, check=False, encoding="utf-8", errors="replace")
                    f_log_temp.write(f"STDOUT:\n{result_temp.stdout}\nSTDERR:\n{result_temp.stderr}\n")
                    if result_temp.returncode != 0:
                        print(f"ERROR: Temp build failed (code {result_temp.returncode}). Log: {build_log_path_temp}"); print(f"Stderr: {result_temp.stderr[:1000]}"); return None, None
                    print(f"Temp engine built. Log: {build_log_path_temp}")
                except Exception as e_build: print(f"Exception during temp build: {e_build}"); return None, None
        cmd_list = [ trtexec_path, f"--loadEngine={engine_path}", "--dumpProfile", "--verbose" ]
        print(f"Profiling engine command: {' '.join(cmd_list)}")
    
    final_cmd_str_list = [str(c) for c in cmd_list]
    with open(log_path, "w", encoding="utf-8") as f_log:
        try:
            result = subprocess.run(final_cmd_str_list, capture_output=True, text=True, check=False, timeout=1800, encoding="utf-8", errors="replace")
            f_log.write(f"STDOUT:\n{result.stdout}\nSTDERR:\n{result.stderr}\n")
            if result.returncode != 0: print(f"ERROR: trtexec failed (code {result.returncode}). Log: {log_path}"); print(f"Stderr: {result.stderr[:1000]}...")
            return result.stdout, result.stderr
        except subprocess.TimeoutExpired as e: print(f"ERROR: trtexec timed out ({e.timeout}s)."); f_log.write("--- TIMEOUT ---\n"); return None, None
        except Exception as e_run: print(f"Exception during trtexec: {e_run}"); f_log.write(f"--- EXCEPTION ---\n{str(e_run)}\n"); return None, None

def main(args):
    if not args.trtexec_path:
        args.trtexec_path = find_trtexec_path()
        if not args.trtexec_path:
            print("ERROR: trtexec.exe not found. Run 'trtexec --help' and provide output if issues persist, or use --trtexec_path."); return
    if not os.path.exists(args.trtexec_path): print(f"ERROR: trtexec_path does not exist: {args.trtexec_path}"); return
    if not os.path.exists(args.onnx_path): print(f"ERROR: onnx_path does not exist: {args.onnx_path}"); return

    model_name_stem = Path(args.onnx_path).stem
    output_dir = Path(args.output_dir); output_dir.mkdir(parents=True, exist_ok=True)
    engine_path = output_dir / f"{model_name_stem}_{args.precision}.engine"

    current_shape_flags = args.shape_flags # Prioritize manual flags
    if not current_shape_flags:
        if "unet" in model_name_stem.lower():
            current_shape_flags = get_dynamic_shapes_for_unet(args.onnx_path, batch_size=args.opt_batch_size, opt_image_size=args.opt_image_size)
        elif "vae" in model_name_stem.lower():
             # For VAEs, let's try fixed shapes first for stability
            current_shape_flags = get_fixed_shapes_for_vae(args.onnx_path, image_size=args.opt_image_size, batch_size=args.opt_batch_size)
        else: # Fallback to general dynamic shape detection if needed
            print(f"Warning: Model type for {model_name_stem} not specifically handled for shape generation. Using generic ONNX shape detection.")
            # Placeholder for a more generic get_model_io_shapes_from_onnx if it's different from UNet's
            # For now, let's assume UNet's dynamic shape logic is a reasonable default if not VAE
            current_shape_flags = get_dynamic_shapes_for_unet(args.onnx_path, batch_size=args.opt_batch_size, opt_image_size=args.opt_image_size)


    build_log_file = output_dir / f"{model_name_stem}_build_{args.precision}.log"
    print(f"\n--- Building Engine for {args.onnx_path} ({args.precision}) ---"); print(f"Build log: {build_log_file}")
    build_stdout, build_stderr = run_trtexec(args.trtexec_path, args.onnx_path, str(engine_path), args.workspace, args.precision, str(build_log_file), build_only=True, shape_flags=current_shape_flags)
    if build_stdout is None: print(f"Exiting: Build failed critically for {args.onnx_path}."); return

    full_build_log = (build_stdout or "") + "\n" + (build_stderr or "")
    fallbacks, unsupported_ops = parse_build_log(full_build_log)
    print("\n--- Build Analysis ---")
    if fallbacks:
        print(f"Found {len(fallbacks)} potential fallback/problematic ops:")
        for i, fb in enumerate(fallbacks): print(f"  {i+1}. Node: '{fb['name']}', Type: '{fb['type']}', Log: {fb['log_line'][:120]}...")
    else: print("No obvious fallbacks detected based on patterns.")
    if unsupported_ops: print(f"\nUnique unsupported/fallback ONNX op types: {', '.join(unsupported_ops)}")

    layer_timings_df = pd.DataFrame()
    all_results = {
        "model_name": model_name_stem, "onnx_path": args.onnx_path, "engine_path": str(engine_path),
        "precision": args.precision, "build_log": str(build_log_file),
        "fallbacks_found": [fb['name'] for fb in fallbacks], "unsupported_op_types": unsupported_ops,
        "profiling_data_summary": None, "profiling_data_full_csv": None, "error": None
    }

    if not os.path.exists(engine_path):
        print(f"Engine {engine_path} not created. Skipping profiling."); all_results["error"] = "Engine build failed."
    else:
        profile_log_file = output_dir / f"{model_name_stem}_profile_{args.precision}.log"
        print(f"\n--- Profiling Engine {engine_path} ---"); print(f"Profile log: {profile_log_file}")
        profile_stdout, profile_stderr = run_trtexec(args.trtexec_path, args.onnx_path, str(engine_path), args.workspace, args.precision, str(profile_log_file), build_only=False, shape_flags=current_shape_flags)
        if profile_stdout is None: print(f"Exiting: Profile failed critically for {engine_path}."); all_results["error"] = "Profiling failed.";
        else:
            full_profile_log = (profile_stdout or "") + "\n" + (profile_stderr or "")
            layer_timings_df = parse_profile_log(full_profile_log)
            all_results["profile_log"] = str(profile_log_file)
            print("\n--- Profile Analysis ---")
            if not layer_timings_df.empty:
                print(f"Top {args.top_n_slowest} slowest layers (avg_time_ms):\n{layer_timings_df.head(args.top_n_slowest).to_string()}")
                all_results["profiling_data_summary"] = layer_timings_df.head(args.top_n_slowest).to_dict(orient='records')
                csv_path = output_dir / f"{model_name_stem}_profile_details_{args.precision}.csv"; layer_timings_df.to_csv(csv_path, index=False)
                print(f"\nFull profiling data saved to: {csv_path}"); all_results["profiling_data_full_csv"] = str(csv_path)
            else:
                print("No layer timings parsed.");
                if profile_stdout and "--dumpProfile" not in profile_stdout and profile_stderr and "--dumpProfile" not in profile_stderr : print("Ensure '--dumpProfile' was used.")

    summary_json_path = output_dir / f"{model_name_stem}_analysis_summary_{args.precision}.json"
    with open(summary_json_path, 'w', encoding='utf-8') as f: json.dump(all_results, f, indent=4)
    print(f"\nAnalysis summary: {summary_json_path}")
    print("\n--- Next Steps for AI ---"); print(f"1. ONNX Model: {args.onnx_path}"); print(f"2. Unsupported op types: {unsupported_ops}"); print(f"3. Fallback node names: {[fb['name'] for fb in fallbacks]}")
    if not layer_timings_df.empty: print(f"4. Top N slowest layers (see summary or CSV):\n{layer_timings_df.head(args.top_n_slowest)[['name', 'type', 'avg_time_ms']].to_string(index=False)}")
    else: print("4. No profiling data for slowest layers.")
    print(f"5. Build log: {build_log_file}"); print(f"6. Profile log: {all_results.get('profile_log', 'N/A')}"); print(f"7. TensorRT version used: (e.g., 10.8.0.43)")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Analyze TensorRT engine build and profile.")
    parser.add_argument("--onnx_path", type=str, required=True)
    parser.add_argument("--trtexec_path", type=str, default=None)
    parser.add_argument("--output_dir", type=str, default="trt_analysis_results")
    parser.add_argument("--workspace", type=int, default=4, help="Workspace size in GB.") # Default to 4GB
    parser.add_argument("--precision", type=str, default="fp32", choices=["fp32", "fp16", "int8"])
    parser.add_argument("--top_n_slowest", type=int, default=10)
    parser.add_argument("--shape_flags", type=str, default="", help="Manual shape flags for trtexec. Use quotes for multiple.")
    parser.add_argument("--opt_batch_size", type=int, default=1, help="Target batch size for OPT shapes.")
    parser.add_argument("--opt_image_size", type=int, default=512, help="Target image size for OPT shapes (e.g., for VAE, UNet latent dim).")
    args = parser.parse_args()
    main(args)