#!/usr/bin/env python3
"""Repack the Qev 0.8B image sidecar with selected Q4_0 matrices."""

import argparse
from pathlib import Path
import re

import gguf


LINEAR = re.compile(r"v\.blk\.\d+\.(attn_out|attn_qkv|ffn_up|ffn_down)\.weight")


def repack(f16_path, q8_path, output, mix):
    source = gguf.GGUFReader(f16_path)
    baseline = gguf.GGUFReader(q8_path)
    for model in (source, baseline):
        if (model.get_field("general.architecture").contents() != "clip"
                or model.get_field("clip.projector_type").contents() != "qwen3vl_merger"):
            raise ValueError("Expected the Qev Qwen3 vision sidecar")
    if source.endianess != gguf.GGUFEndian.LITTLE or baseline.endianess != source.endianess:
        raise ValueError("Expected little-endian GGUF inputs")

    original = {tensor.name: tensor for tensor in source.tensors}
    if set(original) != {tensor.name for tensor in baseline.tensors}:
        raise ValueError("The F16 and Q8 sidecars must contain the same tensors")
    writer = gguf.GGUFWriter(output, "clip", endianess=baseline.endianess)
    for field in baseline.fields.values():
        if field.name.startswith("GGUF.") or field.name in {"general.architecture", "general.file_type"}:
            continue
        kind = field.types[0]
        if field.name == "general.alignment":
            writer.add_custom_alignment(field.contents())
        else:
            subtype = field.types[-1] if kind == gguf.GGUFValueType.ARRAY else None
            writer.add_key_value(field.name, field.contents(), kind, sub_type=subtype)
    writer.add_string("qwen35x.vision.quantization", mix)

    q4 = gguf.GGMLQuantizationType.Q4_0
    converted = 0
    for tensor in baseline.tensors:
        reference = original[tensor.name]
        if tuple(tensor.shape) != tuple(reference.shape):
            raise ValueError(f"Different shapes for {tensor.name}")
        match = LINEAR.fullmatch(tensor.name)
        if match and (mix == "tower-q4" or match[1].startswith("ffn_")):
            if (reference.tensor_type != gguf.GGMLQuantizationType.F16
                    or tensor.tensor_type != gguf.GGMLQuantizationType.Q8_0):
                raise ValueError(f"Unexpected types for {tensor.name}")
            data = gguf.quantize(reference.data, q4)
            writer.add_tensor(tensor.name, data, raw_dtype=q4)
            converted += 1
        else:
            writer.add_tensor(tensor.name, tensor.data, raw_dtype=tensor.tensor_type)

    if converted != {"ffn-q4": 24, "tower-q4": 48}[mix]:
        raise ValueError(f"Unexpected number of quantized Qev matrices: {converted}")
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--f16", required=True, type=Path)
    parser.add_argument("--q8", required=True, type=Path)
    parser.add_argument("--mix", required=True, choices=["ffn-q4", "tower-q4"])
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.output.exists() or args.output.is_symlink():
        parser.error("Choose a new output file")
    repack(args.f16, args.q8, args.output, args.mix)


if __name__ == "__main__":
    main()
