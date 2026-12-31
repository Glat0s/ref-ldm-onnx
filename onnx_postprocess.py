"""ONNX post-processing passes for clean ReF-LDM exports (TensorRT & TensorRT-RTX).

Fuses PyTorch's legacy TorchScript ``GroupNorm`` decomposition
(``Reshape -> InstanceNormalization -> Reshape -> Mul -> Add``) into native
ONNX opset-21 ``GroupNormalization`` (where ``scale`` and ``bias`` have shape
``[C]``), drops orphaned nodes/initializers, and runs full shape inference.
"""

from collections import defaultdict
from typing import Any

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper


def _get_const_arrays(graph: onnx.GraphProto) -> dict[str, np.ndarray]:
    arrays = {init.name: numpy_helper.to_array(init) for init in graph.initializer}
    for node in graph.node:
        if node.op_type == "Constant":
            for attr in node.attribute:
                if attr.name == "value":
                    arrays[node.output[0]] = numpy_helper.to_array(attr.t)
    return arrays


def _drop_unused(graph: onnx.GraphProto) -> None:
    while True:
        used = {name for node in graph.node for name in node.input if name}
        used |= {out.name for out in graph.output}
        dead = [n for n in graph.node if not any(o in used for o in n.output)]
        if not dead:
            break
        for n in dead:
            graph.node.remove(n)

    used_all = {name for node in graph.node for name in node.input if name}
    used_all |= {out.name for out in graph.output}
    kept_inits = [i for i in graph.initializer if i.name in used_all]
    del graph.initializer[:]
    graph.initializer.extend(kept_inits)


def fuse_group_norm_opset21(model: onnx.ModelProto) -> tuple[onnx.ModelProto, int]:
    """Replace decomposed ``nn.GroupNorm`` chains with native opset-21 ``GroupNormalization``.

    Matches the exact TorchScript export pattern:
      ``x -> Reshape([0, G, -1]) -> InstanceNormalization(ones[G], zeros[G], eps)
          -> Reshape(shape(x)) -> Mul(scale[1,C,1,1]) -> Add(bias[1,C,1,1]) -> y``
    (also handles ``Mul``/``Add`` operand commuting and ``Unsqueeze``d scale/bias).
    """
    graph = model.graph
    consts = _get_const_arrays(graph)

    # Also resolve Unsqueeze(const_1d, axes) -> reshaped const
    producers: dict[str, onnx.NodeProto] = {}
    users: dict[str, list[onnx.NodeProto]] = defaultdict(list)
    for node in graph.node:
        for out in node.output:
            producers[out] = node
        for inp in node.input:
            if inp:
                users[inp].append(node)

    def resolve_const_1d(name: str) -> np.ndarray | None:
        arr = consts.get(name)
        if arr is not None:
            return arr
        prod = producers.get(name)
        if prod is not None and prod.op_type in ("Unsqueeze", "Reshape", "Cast"):
            base = resolve_const_1d(prod.input[0])
            if base is not None:
                return base
        return None

    replaced_count = 0
    nodes_to_remove: set[int] = set()
    insertions: list[tuple[int, onnx.NodeProto]] = []

    node_list = list(graph.node)
    node_idx = {id(n): idx for idx, n in enumerate(node_list)}

    for idx, node in enumerate(node_list):
        if node.op_type != "InstanceNormalization":
            continue

        # Verify unit scale and zero bias on InstanceNormalization
        in_scale = resolve_const_1d(node.input[1])
        in_bias = resolve_const_1d(node.input[2])
        if in_scale is None or in_bias is None:
            continue
        if in_scale.ndim != 1 or in_bias.ndim != 1:
            continue
        if not (np.allclose(in_scale, 1.0, atol=1e-6) and np.allclose(in_bias, 0.0, atol=1e-6)):
            continue
        num_groups = int(in_scale.shape[0])
        eps = next((a.f for a in node.attribute if a.name == "epsilon"), 1e-5)

        # Upstream must be Reshape(x, [0, G, -1]) or [1, G, -1]
        pre_reshape = producers.get(node.input[0])
        if pre_reshape is None or pre_reshape.op_type != "Reshape":
            continue
        if len(users[pre_reshape.output[0]]) != 1:
            continue
        x_name = pre_reshape.input[0]

        # Downstream: Reshape -> Mul -> Add
        in_users = users[node.output[0]]
        if len(in_users) != 1 or in_users[0].op_type != "Reshape":
            continue
        post_reshape = in_users[0]

        post_users = users[post_reshape.output[0]]
        if len(post_users) != 1 or post_users[0].op_type != "Mul":
            continue
        mul_node = post_users[0]
        other_mul = mul_node.input[1] if mul_node.input[0] == post_reshape.output[0] else mul_node.input[0]
        scale_arr = resolve_const_1d(other_mul)
        if scale_arr is None:
            continue

        mul_users = users[mul_node.output[0]]
        if len(mul_users) != 1 or mul_users[0].op_type != "Add":
            continue
        add_node = mul_users[0]
        other_add = add_node.input[1] if add_node.input[0] == mul_node.output[0] else add_node.input[0]
        bias_arr = resolve_const_1d(other_add)
        if bias_arr is None:
            continue

        scale_1d = np.asarray(scale_arr, dtype=np.float32).reshape(-1)
        bias_1d = np.asarray(bias_arr, dtype=np.float32).reshape(-1)
        if scale_1d.shape != bias_1d.shape or scale_1d.size % num_groups != 0:
            continue

        gn_prefix = f"fused_gn_{replaced_count}"
        scale_init_name = f"{gn_prefix}_scale"
        bias_init_name = f"{gn_prefix}_bias"
        graph.initializer.append(numpy_helper.from_array(scale_1d, scale_init_name))
        graph.initializer.append(numpy_helper.from_array(bias_1d, bias_init_name))

        gn_node = helper.make_node(
            "GroupNormalization",
            inputs=[x_name, scale_init_name, bias_init_name],
            outputs=[add_node.output[0]],
            name=gn_prefix,
            num_groups=num_groups,
            epsilon=float(eps),
        )

        for dead_n in (pre_reshape, node, post_reshape, mul_node, add_node):
            nodes_to_remove.add(node_idx[id(dead_n)])
        insertions.append((node_idx[id(add_node)], gn_node))
        replaced_count += 1

    if replaced_count > 0:
        insert_map = {pos: gn for pos, gn in insertions}
        rebuilt: list[onnx.NodeProto] = []
        for idx, node in enumerate(node_list):
            if idx in insert_map:
                rebuilt.append(insert_map[idx])
            elif idx not in nodes_to_remove:
                rebuilt.append(node)
        del graph.node[:]
        graph.node.extend(rebuilt)
        _drop_unused(graph)

        # Ensure opset >= 21 (GroupNormalization with [C] scale/bias) and IR >= 10
        for opset in model.opset_import:
            if opset.domain == "" and opset.version < 21:
                opset.version = 21
        if model.ir_version < 10:
            model.ir_version = 10

    return model, replaced_count


def finalize_onnx_model(
    path: str,
    *,
    fuse_groupnorm: bool = True,
) -> dict[str, Any]:
    """Post-process an exported ONNX file in-place: fuse GroupNorm, infer shapes, validate."""
    model = onnx.load(path)
    nodes_before = len(model.graph.node)

    # Infer complete shapes BEFORE GroupNorm fusion because onnx's built-in opset-21
    # GroupNormalization shape inference only propagates dtype and drops spatial dims.
    del model.graph.value_info[:]
    model = onnx.shape_inference.infer_shapes(model)
    saved_vi = {vi.name: vi for vi in model.graph.value_info}

    gn_fused = 0
    if fuse_groupnorm:
        model, gn_fused = fuse_group_norm_opset21(model)
        # Keep value_info entries for surviving tensors (including fused GN outputs)
        live_names = {out for n in model.graph.node for out in n.output if out}
        io_names = {v.name for v in [*model.graph.input, *model.graph.output]}
        del model.graph.value_info[:]
        for name, vi in saved_vi.items():
            if name in live_names and name not in io_names:
                model.graph.value_info.append(vi)
        model = onnx.shape_inference.infer_shapes(model)

    onnx.checker.check_model(model)
    onnx.save(model, path)

    return {
        "nodes_before": nodes_before,
        "nodes_after": len(model.graph.node),
        "gn_fused": gn_fused,
        "value_info": len(model.graph.value_info),
        "opset": model.opset_import[0].version if model.opset_import else 0,
    }
