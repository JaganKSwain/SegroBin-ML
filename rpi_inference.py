"""
SegroBin - Raspberry Pi Edge Inference Script
Runs using lightweight ONNX Runtime (NO heavy PyTorch installation needed on the Pi!)

Raspberry Pi Setup:
    pip install onnxruntime opencv-python numpy
"""

import json
import time
import argparse
import numpy as np
import cv2
import onnxruntime as ort

DEFAULT_CLASSES = ["hazardous", "organic", "recyclable"]
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def preprocess_image(image_bgr: np.ndarray, target_size: int = 224) -> np.ndarray:
    """Prepares raw camera/file frame for MobileNet ONNX input."""
    # Convert BGR (OpenCV) to RGB
    img_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    # Resize to 224x224
    img_resized = cv2.resize(img_rgb, (target_size, target_size), interpolation=cv2.INTER_LINEAR)
    # Normalize to [0, 1]
    img_norm = img_resized.astype(np.float32) / 255.0
    # ImageNet normalization
    img_norm = (img_norm - MEAN) / STD
    # Transpose from (H, W, C) to (C, H, W)
    img_chw = np.transpose(img_norm, (2, 0, 1))
    # Add batch dimension -> (1, C, H, W)
    input_tensor = np.expand_dims(img_chw, axis=0).astype(np.float32)
    return input_tensor


def softmax(x):
    e_x = np.exp(x - np.max(x, axis=1, keepdims=True))
    return e_x / e_x.sum(axis=1, keepdims=True)


class WasteClassifier:
    def __init__(self, model_path: str = "research_results/segrobin_mobilenet.onnx", num_threads: int = 4, haz_threshold: float = 0.45):
        options = ort.SessionOptions()
        options.intra_op_num_threads = num_threads
        options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

        print(f"Loading ONNX model: {model_path} (Threads: {num_threads}, HazThreshold: {haz_threshold:.2f})...")
        self.session = ort.InferenceSession(model_path, options, providers=["CPUExecutionProvider"])
        self.input_name = self.session.get_inputs()[0].name
        self.haz_threshold = haz_threshold

        # Read class list from ONNX metadata if available
        meta = self.session.get_modelmeta().custom_metadata_map
        self.classes = json.loads(meta["classes"]) if "classes" in meta else DEFAULT_CLASSES
        self.haz_idx = self.classes.index("hazardous") if "hazardous" in self.classes else None

    def predict(self, frame_bgr: np.ndarray):
        input_tensor = preprocess_image(frame_bgr)
        
        t0 = time.perf_counter()
        outputs = self.session.run(None, {self.input_name: input_tensor})
        latency_ms = (time.perf_counter() - t0) * 1000.0

        logits = outputs[0]
        probs = softmax(logits)[0]
        argmax_idx = int(np.argmax(probs))

        # Safety override: flag hazardous if probability meets tuned threshold
        safety_override = False
        if self.haz_idx is not None and probs[self.haz_idx] >= self.haz_threshold and argmax_idx != self.haz_idx:
            class_idx = self.haz_idx
            safety_override = True
        else:
            class_idx = argmax_idx
        
        return {
            "class": self.classes[class_idx],
            "confidence": float(probs[class_idx]),
            "safety_override": safety_override,
            "probabilities": {self.classes[i]: float(probs[i]) for i in range(len(self.classes))},
            "latency_ms": latency_ms
        }


def main():
    parser = argparse.ArgumentParser(description="Waste Classification on Raspberry Pi")
    parser.add_argument("--model", type=str, default="research_results/segrobin_mobilenet.onnx", help="Path to .onnx model")
    parser.add_argument("--image", type=str, default=None, help="Path to single image for inference")
    parser.add_argument("--camera", type=int, default=None, help="Camera device index (e.g. 0 for /dev/video0)")
    parser.add_argument("--haz_threshold", type=float, default=0.45, help="Probability threshold for hazardous safety override")
    parser.add_argument("--benchmark", type=int, default=0, help="Run N dummy inference iterations and report latency")
    args = parser.parse_args()

    classifier = WasteClassifier(args.model, haz_threshold=args.haz_threshold)

    if args.benchmark > 0:
        dummy = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)
        # Warmup
        for _ in range(5):
            classifier.predict(dummy)
        latencies = [classifier.predict(dummy)["latency_ms"] for _ in range(args.benchmark)]
        print(f"\n--- Benchmark ({args.benchmark} runs) ---")
        print(f"Mean Latency: {np.mean(latencies):.2f} ms | P95: {np.percentile(latencies, 95):.2f} ms | FPS: {1000.0/np.mean(latencies):.1f}")
        return

    if args.image:
        frame = cv2.imread(args.image)
        if frame is None:
            print(f"Error: Unable to load image at {args.image}")
            return
        result = classifier.predict(frame)
        print("\n--- SegroBin Classification Result ---")
        print(f"Prediction: {result['class'].upper()} ({result['confidence']*100:.1f}%)")
        print(f"Latency:    {result['latency_ms']:.2f} ms")
        print("Probabilities:")
        for cls, prob in result["probabilities"].items():
            print(f"  {cls:12s}: {prob*100:5.2f}%")

    elif args.camera is not None:
        cap = cv2.VideoCapture(args.camera)
        print("\nPress 'q' in the window to quit...")
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break

            result = classifier.predict(frame)
            text = f"{result['class'].upper()} ({result['confidence']*100:.1f}%) - {result['latency_ms']:.1f}ms"
            color = (0, 0, 255) if result['class'] == 'hazardous' else ((0, 255, 0) if result['class'] == 'organic' else (255, 128, 0))
            
            cv2.putText(frame, text, (15, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.9, color, 2)
            cv2.imshow("SegroBin Edge Classifier", frame)

            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
        cap.release()
        cv2.destroyAllWindows()
    else:
        print("Please provide either --image <path> or --camera <index>.")


if __name__ == "__main__":
    main()
