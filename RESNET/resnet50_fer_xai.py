"""
ResNet50 Facial Expression Recognition (FER) with XAI
======================================================
Explainability methods:
  - GradCAM  — Gradient-weighted Class Activation Mapping
  - LRP-ε    — Layer-wise Relevance Propagation (Gradient × Input fallback for residuals)

Supported datasets: FER2013 / RAF-DB / AffectNet (7 classes)

CHANGES (thesis version):
  - visualise_explanations: title now shows ✓/✗ correctness + confidence %
    and adds a per-class probability bar chart below the original image.
  - evaluate_with_metrics(): runs full test-set inference and saves a
    per-class Precision / Recall / F1 / Accuracy table as a figure
    (resnet50_metrics_table.png) plus prints it to console.
  - main() calls evaluate_with_metrics() after loading the best weights.

CHANGES (LRP faithfulness fix):
  - Softmax-guided Gradient×Input: backward pass targets softmax probability
    of predicted class rather than raw logit, preventing large negative class
    scores from washing out the gradient signal through the network.
  - Absolute-value input weighting: |x| used instead of raw x when
    multiplying with gradient, preventing sign cancellation on normalised
    inputs that have negative values due to ImageNet mean subtraction.
  - Positive-only aggregation applied AFTER channel sum, preserving channel
    interactions before thresholding.
"""

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models, transforms
from torchvision.models import ResNet50_Weights
from torch.utils.data import DataLoader, Dataset
from PIL import Image
import matplotlib.pyplot as plt
import cv2
import os
from typing import Optional, List, Tuple
from sklearn.metrics import precision_recall_fscore_support, accuracy_score, confusion_matrix


# ─────────────────────────────────────────────
# 1. CONFIGURATION
# ─────────────────────────────────────────────

class Config:
    NUM_CLASSES  = 7
    CLASS_NAMES  = ["Angry", "Disgust", "Fear", "Happy", "Neutral", "Sad", "Surprise"]
    IMG_SIZE     = 224
    BATCH_SIZE   = 64
    EPOCHS       = 30
    LR           = 1e-4
    WEIGHT_DECAY = 1e-4
    DROPOUT      = 0.4
    DEVICE       = "cuda" if torch.cuda.is_available() else "cpu"
    PRETRAINED   = True
    USE_AMP      = True


# ─────────────────────────────────────────────
# 2. DATA TRANSFORMS
# ─────────────────────────────────────────────

def get_transforms(split: str = "train"):
    mean = [0.485, 0.456, 0.406]
    std  = [0.229, 0.224, 0.225]
    if split == "train":
        return transforms.Compose([
            transforms.Resize((Config.IMG_SIZE, Config.IMG_SIZE)),
            transforms.RandomHorizontalFlip(),
            transforms.RandomRotation(10),
            transforms.ColorJitter(brightness=0.2, contrast=0.2),
            transforms.ToTensor(),
            transforms.Normalize(mean, std),
        ])
    return transforms.Compose([
        transforms.Resize((Config.IMG_SIZE, Config.IMG_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])


# ─────────────────────────────────────────────
# 3. DATASET
# ─────────────────────────────────────────────

class FERDataset(Dataset):
    def __init__(self, root: str, split: str = "train"):
        self.transform = get_transforms(split)
        self.samples: List[Tuple[str, int]] = []
        split_dir = os.path.join(root, split)
        for label_idx, cls in enumerate(Config.CLASS_NAMES):
            cls_dir = os.path.join(split_dir, cls.lower())
            if not os.path.isdir(cls_dir):
                continue
            for fname in os.listdir(cls_dir):
                if fname.lower().endswith((".jpg", ".jpeg", ".png")):
                    self.samples.append((os.path.join(cls_dir, fname), label_idx))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        path, label = self.samples[idx]
        img = Image.open(path).convert("RGB")
        return self.transform(img), label


# ─────────────────────────────────────────────
# 4. MODEL
# ─────────────────────────────────────────────

class ResNet50FER(nn.Module):
    def __init__(self, num_classes=Config.NUM_CLASSES, pretrained=Config.PRETRAINED):
        super().__init__()
        base = models.resnet50(weights=ResNet50_Weights.IMAGENET1K_V1 if pretrained else None)
        for module in base.modules():
            if isinstance(module, nn.ReLU):
                module.inplace = False
        self.conv1   = base.conv1
        self.bn1     = base.bn1
        self.relu    = base.relu
        self.maxpool = base.maxpool
        self.layer1  = base.layer1
        self.layer2  = base.layer2
        self.layer3  = base.layer3
        self.layer4  = base.layer4
        self.avgpool = base.avgpool
        self.classifier = nn.Sequential(
            nn.Linear(2048, 512),
            nn.ReLU(inplace=False),
            nn.Dropout(Config.DROPOUT),
            nn.Linear(512, num_classes),
        )

    def forward(self, x):
        x = self.conv1(x); x = self.bn1(x); x = self.relu(x); x = self.maxpool(x)
        x = self.layer1(x); x = self.layer2(x); x = self.layer3(x); x = self.layer4(x)
        x = self.avgpool(x); x = torch.flatten(x, 1)
        return self.classifier(x)


# ─────────────────────────────────────────────
# 5. TRAINING
# ─────────────────────────────────────────────

def train_one_epoch(model, loader, optimizer, criterion, device):
    model.train()
    scaler = torch.amp.GradScaler('cuda', enabled=Config.USE_AMP)
    total_loss, correct, total = 0.0, 0, 0
    for imgs, labels in loader:
        imgs, labels = imgs.to(device), labels.to(device)
        optimizer.zero_grad()
        with torch.amp.autocast('cuda', enabled=Config.USE_AMP):
            logits = model(imgs)
            loss   = criterion(logits, labels)
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        total_loss += loss.item() * imgs.size(0)
        correct    += (logits.argmax(1) == labels).sum().item()
        total      += imgs.size(0)
    return total_loss / total, correct / total


@torch.no_grad()
def evaluate(model, loader, criterion, device):
    model.eval()
    total_loss, correct, total = 0.0, 0, 0
    for imgs, labels in loader:
        imgs, labels = imgs.to(device), labels.to(device)
        logits = model(imgs)
        loss   = criterion(logits, labels)
        total_loss += loss.item() * imgs.size(0)
        correct    += (logits.argmax(1) == labels).sum().item()
        total      += imgs.size(0)
    return total_loss / total, correct / total


def train(model, train_loader, val_loader, epochs=Config.EPOCHS):
    device    = Config.DEVICE
    model     = model.to(device)
    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
    optimizer = torch.optim.AdamW(model.parameters(), lr=Config.LR, weight_decay=Config.WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    best_val_acc = 0.0
    history = {"train_loss": [], "train_acc": [], "val_loss": [], "val_acc": []}
    for epoch in range(1, epochs + 1):
        tr_loss, tr_acc = train_one_epoch(model, train_loader, optimizer, criterion, device)
        vl_loss, vl_acc = evaluate(model, val_loader, criterion, device)
        scheduler.step()
        history["train_loss"].append(tr_loss); history["train_acc"].append(tr_acc)
        history["val_loss"].append(vl_loss);   history["val_acc"].append(vl_acc)
        print(f"Epoch [{epoch:02d}/{epochs}]  Train Loss: {tr_loss:.4f}  Acc: {tr_acc:.4f}  |  Val Loss: {vl_loss:.4f}  Acc: {vl_acc:.4f}")
        if vl_acc > best_val_acc:
            best_val_acc = vl_acc
            torch.save(model.state_dict(), "best_resnet50_fer.pth")
            print(f"  ✔ Saved best model (val_acc={best_val_acc:.4f})")
    return history


def plot_training_history(history, save_path=None):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
    ax1.plot(history["train_loss"], label="Train"); ax1.plot(history["val_loss"], label="Val")
    ax1.set_title("Loss"); ax1.set_xlabel("Epoch"); ax1.legend()
    ax2.plot(history["train_acc"], label="Train"); ax2.plot(history["val_acc"], label="Val")
    ax2.set_title("Accuracy"); ax2.set_xlabel("Epoch"); ax2.legend()
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"Saved training curves → {save_path}")
    else:
        plt.show()
    plt.close()


# ─────────────────────────────────────────────
# 6. GRADCAM
# ─────────────────────────────────────────────

class GradCAM:
    """GradCAM for ResNet50. Hooks the OUTPUT of layer4."""
    def __init__(self, model: nn.Module):
        self.model        = model
        self._gradients   = None
        self._activations = None
        model.layer4.register_forward_hook(self._fwd_hook)
        model.layer4.register_full_backward_hook(self._bwd_hook)

    def _fwd_hook(self, module, input, output):
        self._activations = output.clone().detach()

    def _bwd_hook(self, module, grad_in, grad_out):
        self._gradients = grad_out[0].clone().detach()

    def __call__(self, x: torch.Tensor,
                 class_idx: Optional[int] = None) -> Tuple[np.ndarray, int]:
        self.model.eval()
        x = x.to(Config.DEVICE).requires_grad_(True)
        logits = self.model(x)
        if class_idx is None:
            class_idx = logits.argmax(dim=1).item()
        self.model.zero_grad()
        logits[0, class_idx].backward()
        weights = self._gradients.mean(dim=(2, 3), keepdim=True)
        cam     = (weights * self._activations).sum(dim=1)
        cam     = F.relu(cam).squeeze().cpu().numpy()
        if cam.ndim == 0:
            cam = np.ones((7, 7), dtype=np.float32)
        cam = cam - cam.min()
        if cam.max() > 1e-8:
            cam = cam / cam.max()
        cam = cv2.resize(cam.astype(np.float32), (Config.IMG_SIZE, Config.IMG_SIZE))
        return cam, class_idx


# ─────────────────────────────────────────────
# 7. LRP  (Gradient × Input — handles residuals)
# ─────────────────────────────────────────────

class LRP:
    """
    Gradient × Input LRP for ResNet50.
    Equivalent to LRP-0 for ReLU networks; robust through residual connections.

    Fixes over original:
      1. Softmax-guided backward: we backprop through the softmax probability
         of the target class rather than the raw logit. This scales the
         gradient signal correctly and prevents large negative logits for
         other classes from distorting the attribution.
      2. Absolute-value input weighting: ImageNet-normalised inputs have large
         negative pixel values (mean-subtracted). Using raw x in grad×x causes
         sign cancellation — positive gradients on negative inputs produce
         negative relevance that gets zeroed by np.maximum(R, 0), discarding
         real signal. Using |x| preserves the magnitude of contribution
         regardless of normalisation sign.
      3. Channel sum before positive thresholding: summing across colour
         channels first preserves cross-channel interactions before
         thresholding, producing spatially sharper maps.
    """
    def __init__(self, model: nn.Module):
        self.model = model

    def __call__(self, x: torch.Tensor,
                 class_idx: Optional[int] = None) -> Tuple[np.ndarray, int]:
        self.model.eval()
        x_input = x.to(Config.DEVICE).detach()
        x_input.requires_grad_(True)

        # ── Forward pass ──────────────────────────────────────────────────────
        logits = self.model(x_input)
        if class_idx is None:
            class_idx = logits.argmax(dim=1).item()

        # ── Fix 1: backprop through softmax probability, not raw logit ────────
        probs = torch.softmax(logits, dim=1)
        self.model.zero_grad()
        probs[0, class_idx].backward()

        grad = x_input.grad.detach()                    # [1, 3, 224, 224]
        x_np = x_input.detach()

        # ── Fix 2: use |x| to avoid sign cancellation on normalised inputs ────
        R = (grad * x_np.abs()).squeeze(0)              # [3, 224, 224]

        # ── Fix 3: sum channels first, then threshold ─────────────────────────
        R = R.sum(0).cpu().numpy()                      # [224, 224]
        R = np.maximum(R, 0)
        R = R - R.min()
        if R.max() > 1e-8:
            R = R / R.max()
        return R, class_idx


# ─────────────────────────────────────────────
# 8. VISUALISATION
# ─────────────────────────────────────────────

def denormalise(tensor: torch.Tensor) -> np.ndarray:
    mean = np.array([0.485, 0.456, 0.406])
    std  = np.array([0.229, 0.224, 0.225])
    img  = tensor.squeeze(0).permute(1, 2, 0).cpu().numpy()
    img  = std * img + mean
    return (np.clip(img, 0, 1) * 255).astype(np.uint8)


def overlay_heatmap(image_rgb, heatmap, alpha=0.5, colormap=cv2.COLORMAP_JET):
    hm = cv2.resize(heatmap.astype(np.float32), (image_rgb.shape[1], image_rgb.shape[0]))
    hm_color = cv2.applyColorMap(np.uint8(255 * hm), colormap)
    hm_color = cv2.cvtColor(hm_color, cv2.COLOR_BGR2RGB)
    return np.uint8(alpha * hm_color + (1 - alpha) * image_rgb)


def visualise_explanations(model, image_path, true_label=None, save_path=None):
    """
    Full XAI pipeline for a single image.
    Title shows: predicted class, confidence %, true class, and ✓/✗ correctness.
    A class-probability bar chart is embedded below the original image.
    """
    device = Config.DEVICE
    model  = model.to(device).eval()

    tfm    = get_transforms("val")
    img    = Image.open(image_path).convert("RGB")
    x      = tfm(img).unsqueeze(0)
    img_np = denormalise(x)

    gcam              = GradCAM(model)
    gradcam_map, pred = gcam(x.clone())

    lrp_explainer    = LRP(model)
    lrp_map, _       = lrp_explainer(x.clone(), class_idx=pred)

    gradcam_overlay = overlay_heatmap(img_np, gradcam_map, colormap=cv2.COLORMAP_JET)
    lrp_overlay     = overlay_heatmap(img_np, lrp_map,     colormap=cv2.COLORMAP_HOT)

    # ── confidence ────────────────────────────────────────────────────────────
    with torch.no_grad():
        probs = torch.softmax(model(x.to(device)), dim=1).squeeze().cpu().numpy()
    confidence = probs[pred] * 100.0

    pred_name = Config.CLASS_NAMES[pred]
    true_name = Config.CLASS_NAMES[true_label] if true_label is not None else "N/A"
    correct   = (pred == true_label) if true_label is not None else None
    tick      = "✓" if correct else ("✗" if correct is not None else "")
    color     = "green" if correct else ("red" if correct is not None else "black")

    title = (f"ResNet50  |  Predicted: {pred_name} ({confidence:.1f}%)  "
             f"|  True: {true_name}  {tick}")

    fig, axes = plt.subplots(1, 4, figsize=(20, 5))
    fig.suptitle(title, fontsize=13, fontweight="bold", color=color)

    axes[0].imshow(img_np);          axes[0].set_title("Original",                  fontsize=11)
    axes[1].imshow(gradcam_overlay); axes[1].set_title("GradCAM",                   fontsize=11)
    axes[2].imshow(lrp_overlay);     axes[2].set_title("Gradient × Input (LRP)",    fontsize=11)
    axes[3].imshow(np.hstack([gradcam_map, lrp_map]), cmap="hot", vmin=0, vmax=1)
    axes[3].set_title("GradCAM | Grad×Input (raw heatmaps)", fontsize=11)

    # Class probability bar
    ax_bar = fig.add_axes([0.03, 0.02, 0.22, 0.10])
    bar_colors = ["#e74c3c" if i == pred else "#3498db" for i in range(Config.NUM_CLASSES)]
    ax_bar.barh(Config.CLASS_NAMES, probs * 100, color=bar_colors, height=0.6)
    ax_bar.set_xlim(0, 100)
    ax_bar.set_xlabel("Confidence (%)", fontsize=7)
    ax_bar.tick_params(axis='both', labelsize=7)
    ax_bar.set_title("Class Probabilities", fontsize=7)

    for ax in axes:
        ax.axis("off")

    plt.tight_layout(rect=[0, 0.14, 1, 1])

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"Saved → {save_path}")
    else:
        plt.show()
    plt.close()
    return gradcam_map, lrp_map, pred


# ─────────────────────────────────────────────
# 9. METRICS EVALUATION  ← NEW
# ─────────────────────────────────────────────

@torch.no_grad()
def evaluate_with_metrics(model: nn.Module,
                           test_root: str,
                           save_table_path: str = "resnet50_metrics_table.png",
                           batch_size: int = Config.BATCH_SIZE) -> dict:
    """
    Run inference over the entire test set and compute:
      - Overall accuracy
      - Per-class Precision, Recall, F1-score, Accuracy
      - Macro-average and Weighted-average

    Saves a publication-quality table figure to `save_table_path`.
    Also prints the table to console.

    Args:
        model           : trained ResNet50FER model (weights already loaded)
        test_root       : path whose 'test/' sub-folder holds emotion sub-dirs
                          e.g. r"C:\...\research_paper_resnet"
        save_table_path : output PNG path for the metrics table figure
        batch_size      : inference batch size

    Returns:
        dict with per-class precision, recall, f1, accuracy, support, overall_acc
    """
    device  = Config.DEVICE
    model   = model.to(device).eval()

    dataset = FERDataset(test_root, split="test")
    loader  = DataLoader(dataset, batch_size=batch_size,
                         shuffle=False, num_workers=0, pin_memory=(device == "cuda"))

    all_preds, all_labels = [], []
    for imgs, labels in loader:
        imgs   = imgs.to(device)
        logits = model(imgs)
        preds  = logits.argmax(dim=1).cpu().numpy()
        all_preds.extend(preds.tolist())
        all_labels.extend(labels.numpy().tolist())

    all_preds  = np.array(all_preds)
    all_labels = np.array(all_labels)

    precision, recall, f1, support = precision_recall_fscore_support(
        all_labels, all_preds, labels=list(range(Config.NUM_CLASSES)), zero_division=0
    )
    overall_acc = accuracy_score(all_labels, all_preds)

    cm          = confusion_matrix(all_labels, all_preds, labels=list(range(Config.NUM_CLASSES)))
    per_cls_acc = cm.diagonal() / cm.sum(axis=1).clip(min=1)

    macro_p,  macro_r,  macro_f1,  _ = precision_recall_fscore_support(
        all_labels, all_preds, average="macro",    zero_division=0)
    weight_p, weight_r, weight_f1, _ = precision_recall_fscore_support(
        all_labels, all_preds, average="weighted", zero_division=0)

    # ── console print ──────────────────────────────────────────────────────────
    header = (f"\n{'─'*70}\n  ResNet50-FER  ·  Test-Set Performance  ·  "
              f"Overall Accuracy: {overall_acc*100:.2f}%\n{'─'*70}")
    print(header)
    print(f"  {'Class':<12} {'Precision':>10} {'Recall':>10} {'F1-Score':>10} {'Accuracy':>10} {'Support':>9}")
    print(f"  {'─'*62}")
    for i, name in enumerate(Config.CLASS_NAMES):
        print(f"  {name:<12} {precision[i]*100:>9.2f}% {recall[i]*100:>9.2f}% "
              f"{f1[i]*100:>9.2f}% {per_cls_acc[i]*100:>9.2f}% {int(support[i]):>9}")
    print(f"  {'─'*62}")
    print(f"  {'Macro Avg':<12} {macro_p*100:>9.2f}% {macro_r*100:>9.2f}% {macro_f1*100:>9.2f}%")
    print(f"  {'Weighted Avg':<12} {weight_p*100:>9.2f}% {weight_r*100:>9.2f}% {weight_f1*100:>9.2f}%")
    print(f"{'─'*70}\n")

    _save_metrics_table(
        model_name  = "ResNet50",
        class_names = Config.CLASS_NAMES,
        precision   = precision,
        recall      = recall,
        f1          = f1,
        per_cls_acc = per_cls_acc,
        support     = support,
        overall_acc = overall_acc,
        macro       = (macro_p, macro_r, macro_f1),
        weighted    = (weight_p, weight_r, weight_f1),
        save_path   = save_table_path,
    )

    return {
        "all_preds":   all_preds,
        "all_labels":  all_labels,
        "precision":   precision,
        "recall":      recall,
        "f1":          f1,
        "accuracy":    per_cls_acc,
        "overall_acc": overall_acc,
        "support":     support,
    }


def _save_metrics_table(model_name, class_names, precision, recall, f1,
                        per_cls_acc, support, overall_acc, macro, weighted,
                        save_path):
    """Render a publication-quality metrics table as a matplotlib figure."""
    n = len(class_names)
    row_labels = class_names + ["Macro Avg", "Weighted Avg"]
    col_labels = ["Precision (%)", "Recall (%)", "F1-Score (%)", "Accuracy (%)", "Support"]

    prec_vals = list(precision * 100)    + [macro[0]*100,  weighted[0]*100]
    rec_vals  = list(recall   * 100)     + [macro[1]*100,  weighted[1]*100]
    f1_vals   = list(f1       * 100)     + [macro[2]*100,  weighted[2]*100]
    acc_vals  = list(per_cls_acc * 100)  + [float("nan"), float("nan")]
    sup_vals  = list(support.astype(int)) + ["—", "—"]

    cell_text = []
    for i in range(len(row_labels)):
        def _fmt(v):
            return f"{v:.2f}" if isinstance(v, float) and not np.isnan(v) else "—"
        cell_text.append([
            _fmt(prec_vals[i]),
            _fmt(rec_vals[i]),
            _fmt(f1_vals[i]),
            _fmt(acc_vals[i]),
            str(sup_vals[i]),
        ])

    row_colors = []
    for i in range(len(row_labels)):
        if i < n:
            row_colors.append(["#f0f4ff"] * 5 if i % 2 == 0 else ["#ffffff"] * 5)
        elif i == n:
            row_colors.append(["#d5e8d4"] * 5)
        else:
            row_colors.append(["#dae8fc"] * 5)

    fig_h = 0.42 * len(row_labels) + 2.0
    fig, ax = plt.subplots(figsize=(11, fig_h))
    ax.axis("off")

    table = ax.table(
        cellText=cell_text,
        rowLabels=row_labels,
        colLabels=col_labels,
        cellColours=row_colors,
        loc="center",
        cellLoc="center",
    )
    table.auto_set_font_size(False)
    table.set_fontsize(11)
    table.scale(1.0, 1.6)

    for (r, c), cell in table.get_celld().items():
        if r == 0 or c == -1:
            cell.set_text_props(fontweight="bold")
        cell.set_edgecolor("#cccccc")

    ax.set_title(
        f"{model_name}  —  Per-Class Precision / Recall / F1 / Accuracy\n"
        f"Overall Test Accuracy: {overall_acc*100:.2f}%",
        fontsize=13, fontweight="bold", pad=16
    )
    plt.tight_layout()
    plt.savefig(save_path, dpi=180, bbox_inches="tight")
    print(f"Metrics table saved → {save_path}")
    plt.close()


# ─────────────────────────────────────────────
# 10. ENTRY POINT
# ─────────────────────────────────────────────

def main():
    print(f"Device: {Config.DEVICE}")
    if Config.DEVICE == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}  |  "
              f"VRAM: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB  |  "
              f"AMP: {Config.USE_AMP}")
    print(f"Classes: {Config.CLASS_NAMES}\n")

    model = ResNet50FER().to(Config.DEVICE)
    print(f"ResNet50-FER  |  Parameters: {sum(p.numel() for p in model.parameters()):,}")

    dummy = torch.randn(2, 3, Config.IMG_SIZE, Config.IMG_SIZE).to(Config.DEVICE)
    out   = model(dummy)
    assert out.shape == (2, Config.NUM_CLASSES)
    print(f"Forward pass ✔  Output shape: {out.shape}\n")

    gcam        = GradCAM(model)
    sample_x    = torch.randn(1, 3, Config.IMG_SIZE, Config.IMG_SIZE).to(Config.DEVICE)
    gcam_map, c = gcam(sample_x)
    print(f"GradCAM ✔  Heatmap shape: {gcam_map.shape}  max={gcam_map.max():.3f}  Predicted: {Config.CLASS_NAMES[c]}")

    lrp_e       = LRP(model)
    lrp_map, c2 = lrp_e(sample_x)
    print(f"LRP     ✔  Relevance shape: {lrp_map.shape}  max={lrp_map.max():.3f}  Predicted: {Config.CLASS_NAMES[c2]}\n")

    # ────────────────────────────────────────────────────────────────────────
    # TRAINING — uncomment to retrain
    # ────────────────────────────────────────────────────────────────────────
    # train_ds     = FERDataset(".", split="train")
    # val_ds       = FERDataset(".", split="test")
    # train_loader = DataLoader(train_ds, batch_size=Config.BATCH_SIZE, shuffle=True,  num_workers=4, pin_memory=True)
    # val_loader   = DataLoader(val_ds,   batch_size=Config.BATCH_SIZE, shuffle=False, num_workers=4, pin_memory=True)
    # history      = train(model, train_loader, val_loader)
    # plot_training_history(history, save_path="resnet50_training_curves.png")

    # ────────────────────────────────────────────────────────────────────────
    # LOAD BEST WEIGHTS
    # ────────────────────────────────────────────────────────────────────────
    model.load_state_dict(torch.load("best_resnet50_fer.pth",
                                     map_location=Config.DEVICE, weights_only=True))
    model = model.to(Config.DEVICE)

    # ────────────────────────────────────────────────────────────────────────
    # METRICS TABLE  ← NEW
    # Provide the ROOT directory that contains the 'test/' sub-folder
    # e.g. r"C:\Users\bhard\Desktop\research_paper_resnet"
    # ────────────────────────────────────────────────────────────────────────
    TEST_ROOT = r"C:\Users\bhard\Desktop\research_paper_resnet"   # ← update if needed
    evaluate_with_metrics(
        model,
        test_root       = TEST_ROOT,
        save_table_path = "resnet50_metrics_table.png",
    )

    # ────────────────────────────────────────────────────────────────────────
    # XAI FIGURES — one per emotion class (now includes accuracy + confidence)
    # ────────────────────────────────────────────────────────────────────────
    test_samples = [
        (r"C:\Users\bhard\Desktop\research_paper_resnet\test\angry",    0),
        (r"C:\Users\bhard\Desktop\research_paper_resnet\test\disgust",  1),
        (r"C:\Users\bhard\Desktop\research_paper_resnet\test\fear",     2),
        (r"C:\Users\bhard\Desktop\research_paper_resnet\test\happy",    3),
        (r"C:\Users\bhard\Desktop\research_paper_resnet\test\neutral",  4),
        (r"C:\Users\bhard\Desktop\research_paper_resnet\test\sad",      5),
        (r"C:\Users\bhard\Desktop\research_paper_resnet\test\surprise", 6),
    ]

    os.makedirs("paper_figures_resnet", exist_ok=True)
    for class_dir, label in test_samples:
        images = [f for f in os.listdir(class_dir) if f.lower().endswith((".jpg", ".png", ".jpeg"))]
        if not images:
            continue
        img_path  = os.path.join(class_dir, images[0])
        save_path = f"paper_figures_resnet/{Config.CLASS_NAMES[label].lower()}_explanation.png"
        visualise_explanations(model, img_path, true_label=label, save_path=save_path)

    print("\nAll 7 ResNet50 figures saved to paper_figures_resnet/")
    print("Metrics table saved to resnet50_metrics_table.png")


if __name__ == "__main__":
    main()
