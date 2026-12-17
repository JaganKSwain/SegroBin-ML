"""
SegroBin - Complete End-to-End Automated ML Pipeline
Features:
  1. Data Loading & Augmentation (224x224 RGB)
  2. Dynamic Inverse Class Frequency Loss (Weighted Cross-Entropy or Focal Loss)
  3. Pretrained MobileNetV3-Large Architecture tailored for Raspberry Pi edge deployment
  4. PyTorch AMP (Automatic Mixed Precision) GPU training + Cosine Annealing LR
  5. Early Stopping based on Validation Macro F1 (prevents overfitting on minority class)
  6. Comprehensive Test Set Evaluation
  7. High-Resolution Research Visualizations (Loss curves, F1/Acc curves, Confusion Matrix, Per-class Bar Chart, ROC Curves)
  8. Research Results Export (JSON + formatted TXT table)
  9. Automatic ONNX Export & Verification for Raspberry Pi
"""

import os
import json
import time
import argparse
import numpy as np
import matplotlib
matplotlib.use('Agg')  # Non-interactive backend for headless / script plotting
import matplotlib.pyplot as plt
import seaborn as sns

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from sklearn.metrics import (
    classification_report, confusion_matrix, f1_score,
    roc_curve, auc
)
from sklearn.preprocessing import label_binarize
from tqdm import tqdm

from model import build_mobilenet, set_seed
from loss import compute_class_weights, FocalLoss
from export_onnx import export_to_onnx


def get_dataloaders(data_dir: str, batch_size: int = 64, img_size: int = 224, num_workers: int = 4):
    train_tf = transforms.Compose([
        transforms.RandomResizedCrop(img_size, scale=(0.8, 1.0)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomVerticalFlip(p=0.3),
        transforms.RandomRotation(degrees=15),
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    val_test_tf = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    train_set = datasets.ImageFolder(os.path.join(data_dir, "train"), transform=train_tf)
    val_set = datasets.ImageFolder(os.path.join(data_dir, "valid"), transform=val_test_tf)
    test_path = os.path.join(data_dir, "test")
    test_set = datasets.ImageFolder(test_path, transform=val_test_tf) if os.path.exists(test_path) else None

    use_cuda = torch.cuda.is_available()
    train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True, num_workers=num_workers, pin_memory=use_cuda)
    val_loader = DataLoader(val_set, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=use_cuda)
    test_loader = DataLoader(test_set, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=use_cuda) if test_set else None

    return train_set, val_set, test_set, train_loader, val_loader, test_loader


def evaluate_model(model, dataloader, criterion, device, class_names):
    model.eval()
    running_loss = 0.0
    all_preds = []
    all_targets = []
    all_probs = []

    with torch.no_grad():
        for inputs, targets in dataloader:
            inputs = inputs.to(device)
            targets = targets.to(device)

            outputs = model(inputs)
            loss = criterion(outputs, targets)
            running_loss += loss.item() * inputs.size(0)

            probs = F.softmax(outputs, dim=1)
            preds = torch.argmax(probs, dim=1)

            all_probs.extend(probs.cpu().numpy())
            all_preds.extend(preds.cpu().numpy())
            all_targets.extend(targets.cpu().numpy())

    total = len(all_targets)
    avg_loss = running_loss / total
    all_preds = np.array(all_preds)
    all_targets = np.array(all_targets)
    all_probs = np.array(all_probs)

    acc = float(np.mean(all_preds == all_targets))
    macro_f1 = float(f1_score(all_targets, all_preds, average='macro'))
    report = classification_report(all_targets, all_preds, target_names=class_names, output_dict=True)
    conf_mat = confusion_matrix(all_targets, all_preds)

    return {
        "loss": avg_loss,
        "acc": acc,
        "macro_f1": macro_f1,
        "report": report,
        "conf_mat": conf_mat,
        "targets": all_targets,
        "preds": all_preds,
        "probs": all_probs
    }


def apply_hazardous_threshold(probs, haz_idx, threshold):
    """Predicts hazardous whenever P(hazardous) >= threshold; otherwise uses argmax."""
    preds = np.argmax(probs, axis=1)
    if haz_idx is not None:
        override_mask = probs[:, haz_idx] >= threshold
        preds = np.where(override_mask, haz_idx, preds)
    return preds


def tune_hazardous_threshold(val_probs, val_targets, class_names):
    """Sweeps hazardous probability thresholds on validation probabilities to maximize Macro F1."""
    if "hazardous" not in class_names:
        return None
    haz_idx = class_names.index("hazardous")
    best_th = None
    best_f1 = -1.0
    best_haz_rec = 0.0

    for th in [0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50]:
        preds = apply_hazardous_threshold(val_probs, haz_idx, th)
        macro_f1 = float(f1_score(val_targets, preds, average='macro'))
        rep = classification_report(val_targets, preds, target_names=class_names, output_dict=True)
        haz_rec = rep["hazardous"]["recall"]
        if macro_f1 > best_f1:
            best_f1 = macro_f1
            best_th = th
            best_haz_rec = haz_rec

    return {"threshold": best_th, "val_macro_f1": best_f1, "val_haz_recall": best_haz_rec}


def evaluate_onnx_on_loader(onnx_path, dataloader, class_names):
    """Evaluates an exported ONNX model on a DataLoader using ONNX Runtime CPUExecutionProvider."""
    import onnxruntime as ort
    session = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
    input_name = session.get_inputs()[0].name
    all_preds = []
    all_targets = []
    for inputs, targets in dataloader:
        logits = session.run(None, {input_name: inputs.numpy()})[0]
        preds = np.argmax(logits, axis=1)
        all_preds.extend(preds)
        all_targets.extend(targets.numpy())
    all_preds = np.array(all_preds)
    all_targets = np.array(all_targets)
    acc = float(np.mean(all_preds == all_targets))
    macro_f1 = float(f1_score(all_targets, all_preds, average='macro'))
    rep = classification_report(all_targets, all_preds, target_names=class_names, output_dict=True)
    return {"acc": acc, "macro_f1": macro_f1, "haz_f1": rep.get("hazardous", {}).get("f1-score", 0.0)}


def generate_research_plots(history, test_results, class_names, plots_dir):
    os.makedirs(plots_dir, exist_ok=True)
    sns.set_theme(style="whitegrid", font_scale=1.1)
    epochs = range(1, len(history["train_loss"]) + 1)
    best_epoch = history.get("best_epoch", int(np.argmax(history["val_macro_f1"]) + 1))

    # 1. Loss Curves
    plt.figure(figsize=(8, 5), dpi=300)
    plt.plot(epochs, history["train_loss"], label="Training Loss", color="#1f77b4", linewidth=2.2)
    plt.plot(epochs, history["val_loss"], label="Validation Loss", color="#ff7f0e", linewidth=2.2, linestyle="--")
    plt.axvline(best_epoch, color="red", linestyle=":", label=f"Best Model (Epoch {best_epoch})")
    plt.title("Training vs Validation Loss", fontsize=14, fontweight="bold", pad=12)
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(plots_dir, "loss_curves.png"))
    plt.close()

    # 2. Accuracy & Macro F1 Curves
    plt.figure(figsize=(8, 5), dpi=300)
    plt.plot(epochs, history["train_acc"], label="Train Accuracy", color="#2ca02c", linewidth=2)
    plt.plot(epochs, history["val_acc"], label="Val Accuracy", color="#17becf", linewidth=2)
    plt.plot(epochs, history["val_macro_f1"], label="Val Macro F1", color="#d62728", linewidth=2.2, linestyle="--")
    plt.axvline(best_epoch, color="gray", linestyle=":", label=f"Best Epoch ({best_epoch})")
    plt.title("Model Convergence: Accuracy & Macro F1", fontsize=14, fontweight="bold", pad=12)
    plt.xlabel("Epoch")
    plt.ylabel("Score")
    plt.ylim([0.0, 1.05])
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(plots_dir, "accuracy_f1_curves.png"))
    plt.close()

    # 3. Normalized Confusion Matrix Heatmap
    cm = test_results["conf_mat"]
    cm_norm = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
    
    plt.figure(figsize=(7, 6), dpi=300)
    annot = np.empty_like(cm, dtype=object)
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            annot[i, j] = f"{cm[i, j]}\n({cm_norm[i, j]*100:.1f}%)"

    sns.heatmap(cm_norm, annot=annot, fmt="", cmap="Blues", cbar=True,
                xticklabels=class_names, yticklabels=class_names)
    plt.title("Test Set Confusion Matrix (Normalized)", fontsize=14, fontweight="bold", pad=12)
    plt.xlabel("Predicted Class", fontweight="bold")
    plt.ylabel("Ground Truth Class", fontweight="bold")
    plt.tight_layout()
    plt.savefig(os.path.join(plots_dir, "confusion_matrix.png"))
    plt.close()

    # 4. Per-Class Metrics Bar Chart
    report = test_results["report"]
    precisions = [report[c]["precision"] * 100 for c in class_names]
    recalls = [report[c]["recall"] * 100 for c in class_names]
    f1s = [report[c]["f1-score"] * 100 for c in class_names]

    x = np.arange(len(class_names))
    width = 0.25

    plt.figure(figsize=(8, 5), dpi=300)
    plt.bar(x - width, precisions, width, label='Precision', color='#4C72B0')
    plt.bar(x, recalls, width, label='Recall', color='#55A868')
    plt.bar(x + width, f1s, width, label='F1-Score', color='#C44E52')

    plt.ylabel('Percentage (%)', fontweight='bold')
    plt.title('Test Set Performance by Class', fontsize=14, fontweight='bold', pad=12)
    plt.xticks(x, [c.capitalize() for c in class_names], fontweight='bold')
    plt.ylim([0, 110])
    plt.legend(loc='lower right')
    for i in range(len(class_names)):
        plt.text(x[i] - width, precisions[i] + 1.5, f"{precisions[i]:.1f}%", ha='center', fontsize=9)
        plt.text(x[i], recalls[i] + 1.5, f"{recalls[i]:.1f}%", ha='center', fontsize=9)
        plt.text(x[i] + width, f1s[i] + 1.5, f"{f1s[i]:.1f}%", ha='center', fontsize=9)
    plt.tight_layout()
    plt.savefig(os.path.join(plots_dir, "per_class_metrics.png"))
    plt.close()

    # 5. Multi-Class ROC Curves
    plt.figure(figsize=(7, 6), dpi=300)
    y_test_bin = label_binarize(test_results["targets"], classes=list(range(len(class_names))))
    colors = ['#e74c3c', '#2ecc71', '#3498db']

    for i, color in zip(range(len(class_names)), colors):
        fpr, tpr, _ = roc_curve(y_test_bin[:, i], test_results["probs"][:, i])
        roc_auc = auc(fpr, tpr)
        plt.plot(fpr, tpr, color=color, lw=2,
                 label=f"{class_names[i].capitalize()} (AUC = {roc_auc:.3f})")

    plt.plot([0, 1], [0, 1], 'k--', lw=1.5, alpha=0.6)
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate', fontweight='bold')
    plt.ylabel('True Positive Rate', fontweight='bold')
    plt.title('Receiver Operating Characteristic (ROC) Curves', fontsize=14, fontweight='bold', pad=12)
    plt.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig(os.path.join(plots_dir, "roc_curves.png"))
    plt.close()

    print(f"✓ Generated all 5 research figures in: {plots_dir}")


def save_reports(history, test_results, class_names, args, output_dir, extra_metrics=None):
    os.makedirs(output_dir, exist_ok=True)
    report = test_results["report"]
    best_epoch = history.get("best_epoch", 1)

    # Save JSON summary
    summary_data = {
        "model_architecture": args.model,
        "seed": args.seed,
        "epochs_trained": len(history["train_loss"]),
        "best_epoch": best_epoch,
        "batch_size": args.batch_size,
        "learning_rate": args.lr,
        "loss_type": args.loss_type,
        "smoothing": args.smoothing,
        "label_smoothing": args.label_smoothing,
        "early_stopping_patience": args.patience,
        "test_accuracy": test_results["acc"],
        "test_macro_f1": test_results["macro_f1"],
        "test_classification_report": report,
        "test_confusion_matrix": test_results["conf_mat"].tolist(),
        "epoch_history": history
    }
    if extra_metrics:
        summary_data.update(extra_metrics)

    json_path = os.path.join(output_dir, "metrics_summary.json")
    with open(json_path, "w") as f:
        json.dump(summary_data, f, indent=2)

    # Save Publication-Ready Text Report
    txt_path = os.path.join(output_dir, "research_report.txt")
    with open(txt_path, "w") as f:
        f.write("=================================================================================\n")
        f.write("             SEGROBIN WASTE CLASSIFICATION RESEARCH REPORT                       \n")
        f.write("=================================================================================\n\n")
        f.write(f"Model Architecture:       {args.model.upper()}\n")
        f.write(f"Target Hardware:          Raspberry Pi Edge Device (ARM NEON optimized)\n")
        f.write(f"Loss Formulation:         {args.loss_type.upper()} (Smoothing={args.smoothing})\n")
        f.write(f"Total Epochs Run:         {len(history['train_loss'])} (Best Epoch: {best_epoch})\n")
        f.write(f"Overall Test Accuracy:    {test_results['acc']*100:.2f}%\n")
        f.write(f"Overall Test Macro F1:    {test_results['macro_f1']:.4f}\n\n")
        f.write("---------------------------------------------------------------------------------\n")
        f.write("                       PER-CLASS PERFORMANCE BREAKDOWN                           \n")
        f.write("---------------------------------------------------------------------------------\n")
        f.write(f"{'Class':<15} | {'Precision':<10} | {'Recall':<10} | {'F1-Score':<10} | {'Support':<8}\n")
        f.write("---------------------------------------------------------------------------------\n")
        for cls in class_names:
            m = report[cls]
            f.write(f"{cls.capitalize():<15} | {m['precision']*100:>8.2f}% | {m['recall']*100:>8.2f}% | {m['f1-score']*100:>8.2f}% | {int(m['support']):>8d}\n")
        f.write("---------------------------------------------------------------------------------\n")
        f.write(f"{'Macro Average':<15} | {report['macro avg']['precision']*100:>8.2f}% | {report['macro avg']['recall']*100:>8.2f}% | {report['macro avg']['f1-score']*100:>8.2f}% | {int(report['macro avg']['support']):>8d}\n")
        f.write(f"{'Weighted Avg':<15} | {report['weighted avg']['precision']*100:>8.2f}% | {report['weighted avg']['recall']*100:>8.2f}% | {report['weighted avg']['f1-score']*100:>8.2f}% | {int(report['weighted avg']['support']):>8d}\n")
        f.write("=================================================================================\n\n")
        f.write("Confusion Matrix:\n")
        f.write(np.array2string(test_results["conf_mat"], separator=', '))
        f.write("\n\nClasses order: " + ", ".join(class_names) + "\n")

    print(f"✓ Saved machine-readable metrics: {json_path}")
    print(f"✓ Saved publication-ready report: {txt_path}")


def run_pipeline(args):
    set_seed(args.seed)
    start_time = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("\n" + "=" * 65)
    print("  SEGROBIN AUTOMATED ML PIPELINE (TRAIN -> TEST -> PLOT -> EXPORT)")
    print(f"  Device: {device} ({torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'})")
    print("=" * 65 + "\n")

    # 1. Load Data
    train_set, val_set, test_set, train_loader, val_loader, test_loader = get_dataloaders(
        args.data_dir, args.batch_size, args.img_size, args.num_workers
    )
    class_names = train_set.classes
    num_classes = len(class_names)
    print(f"Dataset Loaded Successfully: {len(train_set)} train, {len(val_set)} val, {len(test_set) if test_set else 0} test samples.")

    # 2. Compute Loss Weights
    weights = compute_class_weights(train_set, smoothing=args.smoothing).to(device)
    print("\n--- Class Distribution & Assigned Loss Weights ---")
    for idx, cls in enumerate(class_names):
        count = sum(1 for _, t in train_set.samples if t == idx)
        print(f"  [{cls:11s}]: {count:6d} samples  ->  Loss Weight: {weights[idx].item():.4f}")
    print("---------------------------------------------------\n")

    criterion = FocalLoss(alpha=weights, gamma=2.0) if args.loss_type == "focal" else nn.CrossEntropyLoss(weight=weights, label_smoothing=args.label_smoothing)

    # 3. Model & Optimizer
    model = build_mobilenet(
        model_name=args.model,
        num_classes=num_classes,
        pretrained=args.pretrained,
        dropout=args.dropout
    ).to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.max_epochs, eta_min=1e-6)
    scaler = torch.amp.GradScaler('cuda', enabled=torch.cuda.is_available())

    # Training state
    history = {
        "train_loss": [], "train_acc": [],
        "val_loss": [], "val_acc": [], "val_macro_f1": [],
        "val_haz_recall": []
    }
    best_macro_f1 = 0.0
    best_epoch = 1
    patience_counter = 0

    os.makedirs(args.output_dir, exist_ok=True)
    best_model_path = os.path.join(args.output_dir, "best_mobilenet.pth")

    print(f"Starting Training: Max Epochs = {args.max_epochs}, Early Stopping Patience = {args.patience}\n")

    for epoch in range(1, args.max_epochs + 1):
        model.train()
        running_loss = 0.0
        correct = 0
        total = 0

        pbar = tqdm(train_loader, desc=f"Epoch {epoch:02d}/{args.max_epochs:02d}")
        for inputs, targets in pbar:
            inputs = inputs.to(device)
            targets = targets.to(device)

            optimizer.zero_grad()
            with torch.amp.autocast('cuda', enabled=torch.cuda.is_available()):
                outputs = model(inputs)
                loss = criterion(outputs, targets)

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            running_loss += loss.item() * inputs.size(0)
            preds = torch.argmax(outputs, dim=1)
            correct += (preds == targets).sum().item()
            total += targets.size(0)

            pbar.set_postfix({"Loss": f"{loss.item():.4f}", "Acc": f"{(correct/total)*100:.1f}%"})

        scheduler.step()
        train_loss = running_loss / total
        train_acc = correct / total

        # Validation evaluation
        val_res = evaluate_model(model, val_loader, criterion, device, class_names)
        val_haz_recall = val_res["report"].get("hazardous", {}).get("recall", 0.0)

        history["train_loss"].append(train_loss)
        history["train_acc"].append(train_acc)
        history["val_loss"].append(val_res["loss"])
        history["val_acc"].append(val_res["acc"])
        history["val_macro_f1"].append(val_res["macro_f1"])
        history["val_haz_recall"].append(val_haz_recall)

        print(f"[Epoch {epoch:02d}] Train Loss: {train_loss:.4f}, Acc: {train_acc*100:.2f}% | "
              f"Val Loss: {val_res['loss']:.4f}, Acc: {val_res['acc']*100:.2f}%, "
              f"Macro F1: {val_res['macro_f1']:.4f}, Haz Recall: {val_haz_recall*100:.2f}%")

        # Early Stopping & Best Checkpoint check (Monitored on Macro F1)
        if val_res["macro_f1"] > best_macro_f1:
            best_macro_f1 = val_res["macro_f1"]
            best_epoch = epoch
            patience_counter = 0
            torch.save({
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "model_name": args.model,
                "classes": class_names,
                "best_macro_f1": best_macro_f1,
                "val_acc": val_res["acc"]
            }, best_model_path)
            print(f"  ★ New best model checkpoint saved (Macro F1: {best_macro_f1:.4f})")
        else:
            patience_counter += 1
            print(f"  (EarlyStopping patience: {patience_counter}/{args.patience})")
            if patience_counter >= args.patience:
                print(f"\n[!] Early stopping triggered at epoch {epoch}! No improvement for {args.patience} consecutive epochs.")
                break

    history["best_epoch"] = best_epoch
    print(f"\nTraining completed in {(time.time() - start_time) / 60:.2f} minutes.")
    print(f"Restoring best checkpoint from Epoch {best_epoch} (Val Macro F1: {best_macro_f1:.4f})...")

    # 4. Final Evaluation on Test Set
    checkpoint = torch.load(best_model_path, map_location=device)
    model.load_state_dict(checkpoint["model_state_dict"])

    test_res = evaluate_model(model, test_loader, criterion, device, class_names)
    print("\n" + "=" * 65)
    print(f"  FINAL TEST RESULTS (Evaluated with Best Model)")
    print(f"  Test Accuracy: {test_res['acc']*100:.2f}%  |  Test Macro F1: {test_res['macro_f1']:.4f}")
    print("=" * 65)

    # Validation-set Hazardous threshold tuning & Test evaluation
    val_best_res = evaluate_model(model, val_loader, criterion, device, class_names)
    tuned = tune_hazardous_threshold(val_best_res["probs"], val_best_res["targets"], class_names)
    extra_metrics = {}
    if tuned:
        haz_idx = class_names.index("hazardous")
        tuned_preds = apply_hazardous_threshold(test_res["probs"], haz_idx, tuned["threshold"])
        tuned_acc = float(np.mean(tuned_preds == test_res["targets"]))
        tuned_macro_f1 = float(f1_score(test_res["targets"], tuned_preds, average='macro'))
        tuned_rep = classification_report(test_res["targets"], tuned_preds, target_names=class_names, output_dict=True)
        tuned_cm = confusion_matrix(test_res["targets"], tuned_preds)
        print(f"\n[Threshold Tuning] Best Val Threshold = {tuned['threshold']:.2f} "
              f"-> Test Acc: {tuned_acc*100:.2f}%, Test Macro F1: {tuned_macro_f1:.4f}, "
              f"Test Haz Recall: {tuned_rep['hazardous']['recall']*100:.2f}%, "
              f"Test Haz F1: {tuned_rep['hazardous']['f1-score']*100:.2f}%")
        extra_metrics["hazardous_threshold_tuning"] = {
            "tuned_threshold": tuned["threshold"],
            "val_macro_f1": tuned["val_macro_f1"],
            "val_haz_recall": tuned["val_haz_recall"],
            "test_accuracy": tuned_acc,
            "test_macro_f1": tuned_macro_f1,
            "test_hazardous_precision": tuned_rep["hazardous"]["precision"],
            "test_hazardous_recall": tuned_rep["hazardous"]["recall"],
            "test_hazardous_f1": tuned_rep["hazardous"]["f1-score"],
            "test_confusion_matrix": tuned_cm.tolist(),
        }

    # 5. Generate & Save Research Plots
    plots_dir = os.path.join(args.output_dir, "research_plots")
    generate_research_plots(history, test_res, class_names, plots_dir)

    # 6. Automatic ONNX Export (FP32 + INT8) & Verification
    onnx_path = os.path.join(args.output_dir, "segrobin_mobilenet.onnx")
    _, int8_onnx_path, max_diff = export_to_onnx(best_model_path, onnx_path, img_size=args.img_size, quantize_int8=True)
    extra_metrics["onnx_export"] = {
        "fp32_path": onnx_path,
        "fp32_size_mb": round(os.path.getsize(onnx_path) / (1024 * 1024), 2),
        "max_pytorch_onnx_diff": max_diff,
    }
    if int8_onnx_path and os.path.exists(int8_onnx_path):
        int8_eval = evaluate_onnx_on_loader(int8_onnx_path, test_loader, class_names)
        extra_metrics["onnx_export"]["int8_path"] = int8_onnx_path
        extra_metrics["onnx_export"]["int8_size_mb"] = round(os.path.getsize(int8_onnx_path) / (1024 * 1024), 2)
        extra_metrics["onnx_export"]["int8_test_acc"] = int8_eval["acc"]
        extra_metrics["onnx_export"]["int8_test_macro_f1"] = int8_eval["macro_f1"]
        extra_metrics["onnx_export"]["int8_test_haz_f1"] = int8_eval["haz_f1"]
        print(f"✓ INT8 ONNX Test Evaluation -> Acc: {int8_eval['acc']*100:.2f}%, "
              f"Macro F1: {int8_eval['macro_f1']:.4f}, Haz F1: {int8_eval['haz_f1']*100:.2f}%")

    # 7. Save Reports (JSON and Formatted Text)
    save_reports(history, test_res, class_names, args, args.output_dir, extra_metrics=extra_metrics)

    total_time = (time.time() - start_time) / 60
    print("\n" + "=" * 65)
    print(f"  PIPELINE FINISHED IN {total_time:.2f} MINUTES!")
    print(f"  • Best PyTorch Model:  {best_model_path}")
    print(f"  • Raspberry Pi ONNX:   {onnx_path}")
    print(f"  • Research Figures:    {plots_dir}")
    print(f"  • Formatted Report:    {os.path.join(args.output_dir, 'research_report.txt')}")
    print(f"  • Full Metrics JSON:   {os.path.join(args.output_dir, 'metrics_summary.json')}")
    print("=" * 65 + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="SegroBin Automated End-to-End Training & Research Pipeline")
    parser.add_argument("--data_dir", type=str, default="Dataset", help="Dataset directory")
    parser.add_argument("--model", type=str, default="mobilenet_v3_large", choices=["mobilenet_v3_large", "mobilenet_v3_small", "mobilenet_v2"])
    parser.add_argument("--max_epochs", type=int, default=20, help="Maximum epochs to train")
    parser.add_argument("--patience", type=int, default=4, help="Early stopping patience (epochs without Macro F1 gain)")
    parser.add_argument("--batch_size", type=int, default=64, help="Batch size for training")
    parser.add_argument("--lr", type=float, default=3e-4, help="Initial learning rate")
    parser.add_argument("--loss_type", type=str, default="weighted_ce", choices=["weighted_ce", "focal"])
    parser.add_argument("--smoothing", type=float, default=0.75, help="Class weight power smoothing")
    parser.add_argument("--label_smoothing", type=float, default=0.05, help="Cross-entropy label smoothing")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for reproducibility")
    parser.add_argument("--dropout", type=float, default=0.2, help="Classifier dropout rate")
    parser.add_argument("--img_size", type=int, default=224, help="Image resolution")
    parser.add_argument("--num_workers", type=int, default=4, help="DataLoader worker processes")
    parser.add_argument("--pretrained", action="store_true", default=True, help="Load ImageNet pretrained weights")
    parser.add_argument("--output_dir", type=str, default="research_results", help="Directory to save models, reports, and plots")
    args = parser.parse_args()

    run_pipeline(args)
