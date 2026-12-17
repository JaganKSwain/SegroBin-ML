import os
import time
import argparse
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from tqdm import tqdm

from model import build_mobilenet, set_seed
from loss import compute_class_weights, FocalLoss


def get_transforms(img_size=224):
    train_transforms = transforms.Compose([
        transforms.RandomResizedCrop(img_size, scale=(0.8, 1.0)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomVerticalFlip(p=0.3),
        transforms.RandomRotation(degrees=15),
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    val_transforms = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    return train_transforms, val_transforms


def evaluate(model, dataloader, criterion, device, class_names):
    model.eval()
    running_loss = 0.0
    all_preds = []
    all_targets = []

    with torch.no_grad():
        for inputs, targets in dataloader:
            inputs = inputs.to(device)
            targets = targets.to(device)

            outputs = model(inputs)
            loss = criterion(outputs, targets)
            running_loss += loss.item() * inputs.size(0)

            preds = torch.argmax(outputs, dim=1)
            all_preds.extend(preds.cpu().numpy())
            all_targets.extend(targets.cpu().numpy())

    total_samples = len(all_targets)
    epoch_loss = running_loss / total_samples
    all_preds = np.array(all_preds)
    all_targets = np.array(all_targets)

    acc = np.mean(all_preds == all_targets)
    macro_f1 = f1_score(all_targets, all_preds, average='macro')
    report = classification_report(all_targets, all_preds, target_names=class_names, output_dict=True)
    conf_mat = confusion_matrix(all_targets, all_preds)

    return epoch_loss, acc, macro_f1, report, conf_mat


def train_model(args):
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"==================================================")
    print(f" SegroBin Edge ML Training Pipeline (MobileNet)   ")
    print(f" Using Device: {device} ({torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'})")
    print(f"==================================================")

    train_dir = os.path.join(args.data_dir, "train")
    val_dir = os.path.join(args.data_dir, "valid")
    test_dir = os.path.join(args.data_dir, "test")

    train_tf, val_tf = get_transforms(args.img_size)

    train_dataset = datasets.ImageFolder(train_dir, transform=train_tf)
    val_dataset = datasets.ImageFolder(val_dir, transform=val_tf)
    test_dataset = datasets.ImageFolder(test_dir, transform=val_tf) if os.path.exists(test_dir) else None

    class_names = train_dataset.classes
    num_classes = len(class_names)
    print(f"Classes ({num_classes}): {class_names}")

    # Compute class weights to resolve severe class imbalance
    class_weights = compute_class_weights(train_dataset, smoothing=args.smoothing).to(device)
    print("\n--- Class Distribution & Assigned Loss Weights ---")
    for idx, cls in enumerate(class_names):
        count = sum(1 for _, t in train_dataset.samples if t == idx)
        print(f"  [{cls:11s}]: {count:6d} samples  ->  Weight: {class_weights[idx].item():.4f}")
    print("---------------------------------------------------\n")

    # Select loss function
    if args.loss_type == "focal":
        criterion = FocalLoss(alpha=class_weights, gamma=2.0)
        print("Using Loss: Class-Weighted Focal Loss (gamma=2.0)")
    else:
        criterion = nn.CrossEntropyLoss(weight=class_weights, label_smoothing=args.label_smoothing)
        print(f"Using Loss: Weighted Cross-Entropy Loss (label_smoothing={args.label_smoothing})")

    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=torch.cuda.is_available()
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=torch.cuda.is_available()
    )

    model = build_mobilenet(
        model_name=args.model,
        num_classes=num_classes,
        pretrained=args.pretrained,
        dropout=args.dropout
    ).to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-6)
    scaler = torch.amp.GradScaler('cuda', enabled=torch.cuda.is_available())

    os.makedirs(args.output_dir, exist_ok=True)
    best_macro_f1 = 0.0
    patience_counter = 0
    best_model_path = os.path.join(args.output_dir, "best_mobilenet.pth")

    for epoch in range(1, args.epochs + 1):
        model.train()
        running_loss = 0.0
        correct = 0
        total = 0

        pbar = tqdm(train_loader, desc=f"Epoch {epoch}/{args.epochs}")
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

            pbar.set_postfix({"Loss": f"{loss.item():.4f}", "Acc": f"{correct/total:.4f}"})

        scheduler.step()
        train_loss = running_loss / total
        train_acc = correct / total

        # Validation
        val_loss, val_acc, val_macro_f1, val_report, conf_mat = evaluate(
            model, val_loader, criterion, device, class_names
        )

        haz_recall = val_report.get('hazardous', {}).get('recall', 0.0)
        print(f"\n[Epoch {epoch}] Train Loss: {train_loss:.4f} | Train Acc: {train_acc*100:.2f}% "
              f"| Val Loss: {val_loss:.4f} | Val Acc: {val_acc*100:.2f}% | Val Macro F1: {val_macro_f1:.4f} "
              f"| Hazardous Recall: {haz_recall*100:.2f}%")

        # Save checkpoint based on Macro F1 (safeguards against minority class degradation)
        if val_macro_f1 > best_macro_f1:
            best_macro_f1 = val_macro_f1
            patience_counter = 0
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'model_name': args.model,
                'classes': class_names,
                'best_macro_f1': best_macro_f1,
                'val_acc': val_acc
            }, best_model_path)
            print(f" -> Saved new best model checkpoint (Macro F1: {best_macro_f1:.4f}) to {best_model_path}")
        else:
            patience_counter += 1
            print(f" -> EarlyStopping patience: {patience_counter}/{args.patience}")
            if patience_counter >= args.patience:
                print(f"\n[!] Early stopping triggered at epoch {epoch}.")
                break

    print("\n================== Training Complete ==================")
    print(f"Best Validation Macro F1: {best_macro_f1:.4f}")

    # Evaluate on Test Set
    if test_dataset:
        print("\nEvaluating on Test Set with Best Model...")
        checkpoint = torch.load(best_model_path, map_location=device)
        model.load_state_dict(checkpoint['model_state_dict'])
        test_loader = DataLoader(test_dataset, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers)
        test_loss, test_acc, test_macro_f1, test_report, test_conf_mat = evaluate(
            model, test_loader, criterion, device, class_names
        )

        print(f"Test Accuracy: {test_acc*100:.2f}% | Test Macro F1: {test_macro_f1:.4f}")
        print("\nClassification Report (Test Set):")
        for cls in class_names:
            metrics = test_report[cls]
            print(f"  {cls:12s} - Precision: {metrics['precision']:.4f}, Recall: {metrics['recall']:.4f}, F1: {metrics['f1-score']:.4f}")
        print("\nConfusion Matrix:")
        print(test_conf_mat)

    # Optional ONNX export
    if args.export_onnx:
        from export_onnx import export_to_onnx
        onnx_path = os.path.join(args.output_dir, "segrobin_mobilenet.onnx")
        export_to_onnx(best_model_path, onnx_path, img_size=args.img_size)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train MobileNet for SegroBin waste classification with weighted loss.")
    parser.add_argument("--data_dir", type=str, default="Dataset", help="Root directory containing train/valid/test")
    parser.add_argument("--model", type=str, default="mobilenet_v3_large", choices=["mobilenet_v3_large", "mobilenet_v3_small", "mobilenet_v2"])
    parser.add_argument("--epochs", type=int, default=20, help="Maximum number of training epochs")
    parser.add_argument("--patience", type=int, default=4, help="Early stopping patience (epochs without Macro F1 gain)")
    parser.add_argument("--batch_size", type=int, default=64, help="Batch size (64 works well on RTX 4060 8GB)")
    parser.add_argument("--lr", type=float, default=3e-4, help="Initial learning rate")
    parser.add_argument("--loss_type", type=str, default="weighted_ce", choices=["weighted_ce", "focal"])
    parser.add_argument("--smoothing", type=float, default=0.75, help="Class weight power smoothing (0.5 to 1.0)")
    parser.add_argument("--label_smoothing", type=float, default=0.05, help="Cross-entropy label smoothing")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for reproducibility")
    parser.add_argument("--dropout", type=float, default=0.2, help="Classifier dropout rate")
    parser.add_argument("--img_size", type=int, default=224, help="Input image dimension")
    parser.add_argument("--num_workers", type=int, default=4, help="DataLoader worker processes")
    parser.add_argument("--pretrained", action="store_true", default=True, help="Load pretrained ImageNet weights")
    parser.add_argument("--output_dir", type=str, default="checkpoints", help="Directory to save models")
    parser.add_argument("--export_onnx", action="store_true", default=True, help="Automatically export to ONNX after training")
    args = parser.parse_args()

    train_model(args)
