import onnxruntime
import numpy as np
import torch # For creating boolean tensors easily
import os # For path checking
import traceback

def run_minimal_unet_test(onnx_model_path, provider="CPUExecutionProvider"):
    print(f"--- Minimal Test: Loading {onnx_model_path} with {provider} ---")
    
    if not os.path.exists(onnx_model_path):
        print(f"ERROR: ONNX model file not found at {onnx_model_path}")
        return

    # Dummy input shapes (based on your export log for dynamic batch)
    batch_size = 1
    latent_dim = 64 # Assuming image_size 512 / 8 -> latent_height/width is 64
    unet_in_channels = 16
    # unet_out_channels = 8 # Not directly needed for input prep, but good to know

    # Standard inputs
    dummy_x_noisy_plus_lq_latent = np.random.randn(batch_size, unet_in_channels, latent_dim, latent_dim).astype(np.float32)
    dummy_timesteps = np.array([10] * batch_size, dtype=np.int64) # Ensure it matches batch_size
        
    dummy_is_ref_flag_input = np.array([False] * batch_size, dtype=np.bool_) # Shape (batch_size,) as per typical PyTorch bool tensor handling, or (1,) if broadcast
    # ONNX expects shape (1,) for these flags based on export.
    dummy_is_ref_flag_input_onnx = np.array([False], dtype=np.bool_)
    dummy_use_reference_exclusive_path_globally_input_onnx = np.array([False], dtype=np.bool_)


    inputs_dict = {
        'x_noisy_plus_lq_latent': dummy_x_noisy_plus_lq_latent,
        'timesteps': dummy_timesteps,
        'is_ref_flag_input': dummy_is_ref_flag_input_onnx,
        'use_reference_exclusive_path_globally_input': dummy_use_reference_exclusive_path_globally_input_onnx
    }

    # K/V inputs: (onnx_base_name, num_heads, ch_per_head, seq_len_placeholder_name_k, seq_len_placeholder_name_v)
    # Derived directly from your successful export log:
    example_kv_info = [
        ("input_blocks_10_1_attention", 20, 32, "k_seq_len_0", "v_seq_len_0"),
        ("input_blocks_11_1_attention", 20, 32, "k_seq_len_1", "v_seq_len_1"),
        ("input_blocks_4_1_attention", 10, 32, "k_seq_len_2", "v_seq_len_2"),
        ("input_blocks_5_1_attention", 10, 32, "k_seq_len_3", "v_seq_len_3"),
        ("input_blocks_7_1_attention", 10, 32, "k_seq_len_4", "v_seq_len_4"),
        ("input_blocks_8_1_attention", 10, 32, "k_seq_len_5", "v_seq_len_5"),
        ("middle_block_1_attention", 20, 32, "k_seq_len_6", "v_seq_len_6"),
        ("output_blocks_0_1_attention", 20, 32, "k_seq_len_7", "v_seq_len_7"),
        ("output_blocks_1_1_attention", 20, 32, "k_seq_len_8", "v_seq_len_8"),
        ("output_blocks_2_1_attention", 20, 32, "k_seq_len_9", "v_seq_len_9"),
        ("output_blocks_3_1_attention", 10, 32, "k_seq_len_10", "v_seq_len_10"),
        ("output_blocks_4_1_attention", 10, 32, "k_seq_len_11", "v_seq_len_11"),
        ("output_blocks_5_1_attention", 10, 32, "k_seq_len_12", "v_seq_len_12"),
        ("output_blocks_6_1_attention", 10, 32, "k_seq_len_13", "v_seq_len_13"),
        ("output_blocks_7_1_attention", 10, 32, "k_seq_len_14", "v_seq_len_14"),
        ("output_blocks_8_1_attention", 10, 32, "k_seq_len_15", "v_seq_len_15"),
    ]

    print("Generating K/V inputs for the minimal test...")
    # Use a consistent dummy sequence length for all K/V for this test
    # The model supports dynamic seq_len, but for testing, a fixed one is fine.
    # This should match the latent_dim * latent_dim if K/V come from a reference image of same spatial size as x_noisy_plus_lq_latent
    dummy_kv_seq_len = latent_dim * latent_dim # e.g., 64*64 = 4096

    for layer_base_name, num_h, ch_p_h, _, _ in example_kv_info:
        k_input_name_onnx = f"{layer_base_name}_k_ext"
        v_input_name_onnx = f"{layer_base_name}_v_ext"

        dummy_k = np.random.randn(batch_size, num_h, ch_p_h, dummy_kv_seq_len).astype(np.float32)
        dummy_v = np.random.randn(batch_size, num_h, ch_p_h, dummy_kv_seq_len).astype(np.float32)
        
        inputs_dict[k_input_name_onnx] = dummy_k
        inputs_dict[v_input_name_onnx] = dummy_v
        # print(f"  Added dummy K/V for {layer_base_name}: K shape {dummy_k.shape}, V shape {dummy_v.shape}")
        # print(f"    K input name: {k_input_name_onnx}, V input name: {v_input_name_onnx}")


    try:
        sess_options = onnxruntime.SessionOptions()
        # sess_options.log_severity_level = 0 # Max verbose for ORT
        
        providers_list = []
        if provider == "TensorrtExecutionProvider":
            if not onnxruntime.get_available_providers() or 'TensorrtExecutionProvider' not in onnxruntime.get_available_providers():
                print("ERROR: TensorrtExecutionProvider is not available in this ONNX Runtime build.")
                return
            if not os.path.exists("minimal_test_trt_cache"):
                os.makedirs("minimal_test_trt_cache")
            trt_options = {
                'trt_fp16_enable': False, 
                'trt_engine_cache_enable': True,
                'trt_engine_cache_path': "minimal_test_trt_cache", # Ensure this directory exists
                'trt_builder_optimization_level': 3,
                'trt_max_workspace_size': 2 << 30, # 2GB
                # 'trt_timing_cache_enable': True, # Optional
                # 'trt_timing_cache_path': "minimal_test_trt_cache", # Optional
            }
            
            trt_ep_options = {
                # 'trt_max_workspace_size': 3 << 30,  # Dimensione massima dello spazio di lavoro in bytes
                'trt_engine_cache_enable': True,
                'trt_engine_cache_path': "tensorrt-engines",
                'trt_timing_cache_enable': True,
                'trt_timing_cache_path': "tensorrt-engines",
                'trt_dump_ep_context_model': True,
                'trt_ep_context_file_path': "tensorrt-engines",
                'trt_layer_norm_fp32_fallback': True,
                'trt_dump_ep_context_model': True,
                #'trt_fp16_enable': False,  # Disable FP16 to prioritize accuracy
                'trt_builder_optimization_level': 5,
            }
            providers_list = [
                (provider, trt_ep_options),
                ('CUDAExecutionProvider', {}), 
                ('CPUExecutionProvider', {})
            ]
        elif provider == "CUDAExecutionProvider":
            if not onnxruntime.get_available_providers() or 'CUDAExecutionProvider' not in onnxruntime.get_available_providers():
                print("ERROR: CUDAExecutionProvider is not available in this ONNX Runtime build.")
                return
            providers_list = [
                (provider, {}),
                ('CPUExecutionProvider', {})
            ]
        else: # CPU
            providers_list = ['CPUExecutionProvider']

        print(f"Minimal Test: Creating session with providers: {providers_list}")
        ort_session = onnxruntime.InferenceSession(onnx_model_path, sess_options=sess_options, providers=providers_list)
        print("Minimal Test: ONNX session created successfully.")

        # Verify all inputs expected by the model are in inputs_dict
        model_input_names_from_session = {inp.name for inp in ort_session.get_inputs()}
        print(f"Minimal Test: Model expects inputs: {model_input_names_from_session}")
        print(f"Minimal Test: We are providing inputs: {set(inputs_dict.keys())}")
        
        missing_inputs = model_input_names_from_session - set(inputs_dict.keys())
        if missing_inputs:
            print(f"ERROR: Minimal test is missing inputs required by the ONNX model: {missing_inputs}")
            return
        
        extra_inputs = set(inputs_dict.keys()) - model_input_names_from_session
        if extra_inputs:
            print(f"WARNING: Minimal test is providing extra inputs not in the ONNX model: {extra_inputs}")
            for extra_key in list(extra_inputs): # Iterate over a copy for safe deletion
                del inputs_dict[extra_key]


        print("Minimal Test: Running inference...")
        outputs = ort_session.run(None, inputs_dict)
        print(f"Minimal Test: Inference successful. Output 0 shape: {outputs[0].shape}")
        print(f"--- Minimal Test for {provider} PASSED ---")


    except Exception as e:
        print(f"ERROR in minimal test for {onnx_model_path} with {provider}:")
        print(f"  Exception type: {type(e)}")
        print(f"  Exception message: {e}")
        print("  Full traceback:")
        traceback.print_exc()
        print(f"--- Minimal Test for {provider} FAILED ---")

if __name__ == "__main__": 
    unet_model_path = "models_onnx/ref_ldm_unet_external_kv.onnx"
    
    print("\nStarting test with CPUExecutionProvider...")
    run_minimal_unet_test(unet_model_path, provider="CPUExecutionProvider")
    
    if 'CUDAExecutionProvider' in onnxruntime.get_available_providers():
        print("\nStarting test with CUDAExecutionProvider...")
        run_minimal_unet_test(unet_model_path, provider="CUDAExecutionProvider")
    else:
        print("\nCUDAExecutionProvider not available, skipping CUDA test.")

    if 'TensorrtExecutionProvider' in onnxruntime.get_available_providers():
        print("\nStarting test with TensorrtExecutionProvider...")
        # Ensure cache directory exists for TRT
        if not os.path.exists("minimal_test_trt_cache"):
            os.makedirs("minimal_test_trt_cache")
        run_minimal_unet_test(unet_model_path, provider="TensorrtExecutionProvider")
    else:
        print("\nTensorrtExecutionProvider not available, skipping TensorRT test.")