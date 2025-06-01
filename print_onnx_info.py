import onnx
from onnx import numpy_helper

def print_model_io_shapes(onnx_model_path):
    # Load the ONNX model
    model = onnx.load(onnx_model_path)
    graph = model.graph

    print("Model Inputs:")
    for input_tensor in graph.input:
        shape = []
        for dim in input_tensor.type.tensor_type.shape.dim:
            dim_val = dim.dim_value if dim.HasField("dim_value") else "None"
            shape.append(dim_val)
        print(f"  Name: {input_tensor.name}, Shape: {shape}")

    print("\nModel Outputs:")
    for output_tensor in graph.output:
        shape = []
        for dim in output_tensor.type.tensor_type.shape.dim:
            dim_val = dim.dim_value if dim.HasField("dim_value") else "None"
            shape.append(dim_val)
        print(f"  Name: {output_tensor.name}, Shape: {shape}")

# Example usage:
# Replace 'model.onnx' with the path to your ONNX model file
print_model_io_shapes('models_onnx/ref_ldm_unet_external_kv.onnx')
