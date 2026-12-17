# SegroBin Edge ML: Waste Classification on Raspberry Pi

This project trains a **MobileNetV3** model to classify waste images into three categories:
- **`hazardous`**
- **`organic`** (biodegradable)
- **`recyclable`**

It incorporates **dynamic weighted loss** to solve the ~8:1 class imbalance for hazardous waste and includes a direct export pipeline to **ONNX Runtime** for low-latency inference on a Raspberry Pi.

---

## 1. Why MobileNetV3 for Raspberry Pi?

- **Tailored for ARM CPUs**: Employs hard-swish activations and squeeze-and-excitation blocks optimized for ARM NEON SIMD vectorization.
- **Latency**: Runs in **~20–35 ms** on Raspberry Pi 4/5 with ONNX Runtime (CPU).
- **Lightweight Footprint**: Model size is only **~15 MB** (or ~5 MB with INT8 quantization).

---

## 2. Dataset Imbalance & Weighted Loss

In the training dataset:
- `hazardous`: **3,141** samples
- `organic`: **25,968** samples
- `recyclable`: **26,076** samples

Because hazardous waste represents only **~5.7%** of training images, a standard Cross-Entropy loss will ignore hazardous items while still scoring >90% overall accuracy.

### Solution:
[loss.py](file:///c:/Users/jagan/OneDrive/Documents/SegroBin/ml/loss.py) computes smoothed inverse-frequency weights:
$$w_c = \left(\frac{N}{K \cdot N_c}\right)^\alpha$$
Hazardous receives an **~5x–8x loss penalty**, forcing the gradients to prioritize learning hazardous visual markers.

---

## 3. Training on PC / GPU (RTX 4060)

### Step A: Setup Virtual Environment (Python 3.11)
```powershell
py -3.11 -m venv venv
.\venv\Scripts\Activate.ps1

# Install PyTorch with CUDA 12.1+ support
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121

# Install remaining dependencies
pip install -r requirements.txt
```

### Step B: Run the Full End-to-End Pipeline
To run the automated script that trains, early stops, validates, tests, exports ONNX, and generates research figures:
```powershell
python run_all.py --max_epochs 20 --patience 4 --batch_size 64
```

Outputs generated inside `research_results/`:
* **`best_mobilenet.pth`**: Best checkpoint based on peak Validation Macro F1.
* **`segrobin_mobilenet.onnx`**: Ready-to-deploy model for the Raspberry Pi.
* **`metrics_summary.json`**: Machine-readable full log and evaluation stats.
* **`research_report.txt`**: Formatted summary table for research papers/reports.
* **`research_plots/`**:
  * `loss_curves.png`: Training vs Validation loss curve over epochs.
  * `accuracy_f1_curves.png`: Accuracy & Macro F1 convergence curves with best-epoch indicator.
  * `confusion_matrix.png`: Normalized Seaborn heatmap with sample counts and percentages.
  * `per_class_metrics.png`: Grouped bar chart comparing Precision, Recall, and F1 across classes.
  * `roc_curves.png`: Multi-class One-vs-Rest ROC curves with per-class AUC scores.

---

## 4. Deploying to Raspberry Pi

On the Raspberry Pi, you **do not** need to install heavy PyTorch! Only install lightweight ONNX Runtime and OpenCV:

```bash
sudo apt-get update
sudo apt-get install -y python3-opencv python3-pip
pip install onnxruntime numpy
```

Copy `checkpoints/segrobin_mobilenet.onnx` and `rpi_inference.py` to your Raspberry Pi, then run:

### Single Image Test:
```bash
python rpi_inference.py --model segrobin_mobilenet.onnx --image test_sample.jpg
```

### Live Camera / WebCam Loop:
```bash
python rpi_inference.py --model segrobin_mobilenet.onnx --camera 0
```
