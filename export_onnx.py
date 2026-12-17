import os
import json
import argparse
import torch
import onnx
import onnxruntime as ort
from onnxruntime.quantization import quantize_dynamic, QuantType
import numpy as np
from model import build_mobilenet


def quantize_onnx_int8(fp32_onnx_path: str, int8_onnx_path: str):
    """Applies dynamic INT8 weight quantization to an FP32 ONNX model for faster ARM CPU inference."""
    print(f"\n--- Quantizing ONNX to INT8 ---")
    quantize_dynamic(
        model_input=fp32_onnx_path,
        model_output=int8_onnx_path,
        weight_type=QuantType.QUInt8,
    )
    onnx_int8 = onnx.load(int8_onnx_path)
    onnx.checker.check_model(onnx_int8)

    fp32_mb = os.path.getsize(fp32_onnx_path) / (1024 * 1024)
    int8_mb = os.path.getsize(int8_onnx_path) / (1024 * 1024)
    print(f"✓ INT8 quantization complete! Size: {int8_mb:.2f} MB (down from {fp32_mb:.2f} MB)")
    return int8_mb


def export_to_onnx(checkpoint_path: str, output_onnx_path: str, img_size: int = 224, quantize_int8: bool = True):
    """
    Exports a trained PyTorch MobileNet model to ONNX format optimized for Raspberry Pi / ONNX Runtime.
    """
    print(f"\n--- Exporting to ONNX ---")
    print(f"Loading checkpoint from: {checkpoint_path}")
    
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    model_name = checkpoint.get("model_name", "mobilenet_v3_large")
    classes = checkpoint.get("classes", ["hazardous", "organic", "recyclable"])
    
    model = build_mobilenet(model_name=model_name, num_classes=len(classes), pretrained=False)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    dummy_input = torch.randn(1, 3, img_size, img_size, dtype=torch.float32)

    os.makedirs(os.path.dirname(output_onnx_path) or ".", exist_ok=True)
    
    print(f"Exporting ONNX graph to: {output_onnx_path}")
    torch.onnx.export(
        model,
        dummy_input,
        output_onnx_path,
        export_params=True,
        opset_version=17,
        do_constant_folding=True,
        input_names=["input"],
        output_names=["output"],
        dynamic_axes={"input": {0: "batch_size"}, "output": {0: "batch_size"}}
    )

    # Verify ONNX model integrity and embed class metadata
    onnx_model = onnx.load(output_onnx_path)
    meta = onnx_model.metadata_props.add()
    meta.key = "classes"
    meta.value = json.dumps(classes)
    onnx.save(onnx_model, output_onnx_path)
    onnx.checker.check_model(onnx_model)
    print("✓ ONNX model syntax and integrity verified successfully.")

    # Test inference using ONNX Runtime
    session = ort.InferenceSession(output_onnx_path, providers=["CPUExecutionProvider"])
    ort_inputs = {session.get_inputs()[0].name: dummy_input.numpy()}
    ort_outs = session.run(None, ort_inputs)

    # Compare with PyTorch output
    with torch.no_grad():
        torch_out = model(dummy_input).numpy()
    max_diff = float(np.max(np.abs(torch_out - ort_outs[0])))
    np.testing.assert_allclose(torch_out, ort_outs[0], rtol=1e-03, atol=1e-05)
    print(f"✓ Numerical validation passed! Max diff: {max_diff:.6f}")
    
    size_mb = os.path.getsize(output_onnx_path) / (1024 * 1024)
    print(f"✓ Export complete! ONNX file size: {size_mb:.2f} MB")
    print(f"Target classes: {classes}")

    int8_path = None
    if quantize_int8:
        base, ext = os.path.splitext(output_onnx_path)
        int8_path = f"{base}_int8{ext}"
        quantize_onnx_int8(output_onnx_path, int8_path)

    return output_onnx_path, int8_path, max_diff


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Export trained PyTorch MobileNet model to ONNX")
    parser.add_argument("--checkpoint", type=str, default="checkpoints/best_mobilenet.pth", help="Path to .pth checkpoint")
    parser.add_argument("--output", type=str, default="checkpoints/segrobin_mobilenet.onnx", help="Path to save .onnx file")
    parser.add_argument("--img_size", type=int, default=224, help="Input image dimension")
    parser.add_argument("--no_int8", action="store_true", help="Skip dynamic INT8 quantization")
    args = parser.parse_args()

    export_to_onnx(args.checkpoint, args.output, args.img_size, quantize_int8=not args.no_int8)
