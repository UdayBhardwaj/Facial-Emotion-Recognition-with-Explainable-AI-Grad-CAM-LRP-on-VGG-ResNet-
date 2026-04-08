"""
VGG16 Facial Expression Recognition (FER) with XAI
====================================================
Explainability methods:
  - LRP  (Layer-wise Relevance Propagation)
  - GradCAM (Gradient-weighted Class Activation Mapping)

Supported datasets: FER2013 / RAF-DB / AffectNet (7 classes)
Author: Research Paper Implementation

CHANGES (v3 — conservative faithfulness fix):
  Diagnosis of v2 failure:
    ε=0.25 with sign(z) stabilisation absorbed too much relevance,
    making the heatmap nearly uniform → insertion AUC dropped to 29%.
    γ=0.25 amplified the problem.  One-hot init was too disconnected
    from the model's output scale.

  v3 fixes (conservative, incremental from v1 baseline):
    1. Relevance init: raw logit (not softmax, not one-hot).
    2. Composite rule with SMALL ε:
         - Input conv (idx 0):   z^B with per-channel bounds
         - Lower conv (idx 1–16): α1β0 (positive-only, no parameter)
         - Upper conv (idx 17+):  ε-rule (ε = 1e-6)
         - All FC layers:         ε-rule (ε = 1e-6)
    3. Per-channel z^B bounds for ImageNet normalisation.
    4. Dropout skipped, avgpool explicit (same as v1).
"""

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models, transforms
from torch.utils.data import DataLoader, Dataset
from PIL import Image
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import cv2
import os
from typing import Optional, Tuple, List
from sklearn.metrics import precision_recall_fscore_support, accuracy_score, confusion_matrix


# ─────────────────────────────────────────────
# 1. CONFIGURATION
# ─────────────────────────────────────────────

class Config:
    NUM_CLASSES   = 7
    CLASS_NAMES   = ["Angry", "Disgust", "Fear", "Happy", "Neutral", "Sad", "Surprise"]
    IMG_SIZE      = 224
    BATCH_SIZE    = 64
    EPOCHS        = 30
    LR            = 1e-4
    WEIGHT_DECAY  = 1e-4
    DROPOUT       = 0.5
    DEVICE        = "cuda" if torch.cuda.is_available() else "cpu"
    PRETRAINED    = True
    USE_AMP       = True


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
    else:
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
        for label_idx, class_name in enumerate(Config.CLASS_NAMES):
            class_dir = os.path.join(split_dir, class_name.lower())
            if not os.path.isdir(class_dir):
                continue
            for fname in os.listdir(class_dir):
                if fname.lower().endswith((".jpg", ".jpeg", ".png")):
                    self.samples.append((os.path.join(class_dir, fname), label_idx))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        path, label = self.samples[idx]
        img = Image.open(path).convert("RGB")
        return self.transform(img), label


# ─────────────────────────────────────────────
# 4. VGG16 FER MODEL
# ─────────────────────────────────────────────

class VGG16FER(nn.Module):
    def __init__(self, num_classes: int = Config.NUM_CLASSES, pretrained: bool = Config.PRETRAINED):
        super().__init__()
        base = models.vgg16(weights=models.VGG16_Weights.IMAGENET1K_V1 if pretrained else None)
        self.features = base.features
        self.avgpool  = base.avgpool
        for module in self.features.modules():
            if isinstance(module, nn.ReLU):
                module.inplace = False
        self.classifier = nn.Sequential(
            nn.Linear(512 * 7 * 7, 4096),
            nn.ReLU(inplace=False),
            nn.Dropout(Config.DROPOUT),
            nn.Linear(4096, 1024),
            nn.ReLU(inplace=False),
            nn.Dropout(Config.DROPOUT),
            nn.Linear(1024, num_classes),
        )
        self._last_conv = "features.26"

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        x = self.classifier(x)
        return x


# ─────────────────────────────────────────────
# 5. TRAINING UTILITIES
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


def train(model, train_loader, val_loader, epochs: int = Config.EPOCHS):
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
        history["train_loss"].append(tr_loss)
        history["train_acc"].append(tr_acc)
        history["val_loss"].append(vl_loss)
        history["val_acc"].append(vl_acc)
        print(f"Epoch [{epoch:02d}/{epochs}]  "
              f"Train Loss: {tr_loss:.4f}  Acc: {tr_acc:.4f}  |  "
              f"Val Loss: {vl_loss:.4f}  Acc: {vl_acc:.4f}")
        if vl_acc > best_val_acc:
            best_val_acc = vl_acc
            torch.save(model.state_dict(), "best_vgg16_fer.pth")
            print(f"  ✔ Saved best model (val_acc={best_val_acc:.4f})")
    return history


# ─────────────────────────────────────────────
# 6. GRADCAM
# ─────────────────────────────────────────────

class GradCAM:
    def __init__(self, model: nn.Module, target_layer: nn.Module):
        self.model        = model
        self.target_layer = target_layer
        self._gradients   = None
        self._activations = None
        self._register_hooks()

    def _register_hooks(self):
        def forward_hook(module, input, output):
            self._activations = output.clone().detach()
        def backward_hook(module, grad_in, grad_out):
            self._gradients = grad_out[0].clone().detach()
        self.target_layer.register_forward_hook(forward_hook)
        self.target_layer.register_full_backward_hook(backward_hook)

    def __call__(self, x: torch.Tensor, class_idx: Optional[int] = None) -> np.ndarray:
        self.model.eval()
        x = x.to(Config.DEVICE).requires_grad_(True)
        logits = self.model(x)
        if class_idx is None:
            class_idx = logits.argmax(dim=1).item()
        self.model.zero_grad()
        logits[0, class_idx].backward()
        weights = self._gradients.mean(dim=(2, 3), keepdim=True)
        cam     = (weights * self._activations).sum(dim=1, keepdim=True)
        cam     = F.relu(cam).squeeze().cpu().numpy()
        cam -= cam.min()
        if cam.max() > 0:
            cam /= cam.max()
        cam = cv2.resize(cam, (x.shape[-1], x.shape[-2]))
        return cam, class_idx


# ─────────────────────────────────────────────
# 7. LRP  (v3: conservative composite)
# ─────────────────────────────────────────────

class LRP:
    """
    LRP for VGG16-FER — conservative composite strategy.

    Composite rules:
      - Input conv (idx 0):        z^B rule (per-channel pixel bounds)
      - Lower conv (idx 1–16):     α1β0 (positive contributions only)
      - Upper conv (idx 17+):      ε-rule (ε = 1e-6)
      - All FC layers:             ε-rule (ε = 1e-6)

    Relevance init: raw logit value.
    Dropout: skipped.  Avgpool: explicit propagation.
    """
    LOWER_UPPER_BOUNDARY = 16

    def __init__(self, model: nn.Module, eps: float = 1e-6):
        self.model = model
        self.eps   = eps
        self._feature_layers    = list(model.features.children())
        self._classifier_layers = list(model.classifier.children())

    # ── ε-rule (small stabiliser) ────────────────────────────────────────────

    def _lrp_eps(self, layer, a, r):
        """Standard ε-rule with small additive stabiliser."""
        a = a.detach().requires_grad_(True)
        z = layer(a) + self.eps
        s = (r.detach() / z).detach()
        (z * s).sum().backward()
        return (a * a.grad).detach()

    # ── α1β0-rule (positive contributions only) ─────────────────────────────

    def _lrp_alpha1beta0(self, layer, a, r):
        """
        LRP-α1β0: only propagates through positive pre-activations.
        Produces sharply focused, positive-only relevance maps.
        No tunable parameter — cleaner than γ-rule.
        """
        a = a.detach().requires_grad_(True)
        z = layer(a)
        z_pos = z.clamp(min=0) + 1e-9
        s = (r.detach() / z_pos).detach()
        (z_pos * s).sum().backward()
        return (a * a.grad).detach()

    # ── z^B-rule (first conv, per-channel bounds) ────────────────────────────

    def _lrp_zb(self, layer, a, r):
        """z^B-rule with per-channel ImageNet normalisation bounds."""
        mean = torch.tensor([0.485, 0.456, 0.406], device=a.device).view(1, 3, 1, 1)
        std  = torch.tensor([0.229, 0.224, 0.225], device=a.device).view(1, 3, 1, 1)
        lo = ((0.0 - mean) / std).expand_as(a)
        hi = ((1.0 - mean) / std).expand_as(a)

        a = a.detach().requires_grad_(True)
        l = lo.detach().clone().requires_grad_(True)
        h = hi.detach().clone().requires_grad_(True)

        wp = layer.weight.clamp(min=0)
        wn = layer.weight.clamp(max=0)
        z = (F.conv2d(a, layer.weight, bias=layer.bias,
                      stride=layer.stride, padding=layer.padding)
           - F.conv2d(l, wp, bias=None, stride=layer.stride, padding=layer.padding)
           - F.conv2d(h, wn, bias=None, stride=layer.stride, padding=layer.padding))
        z = z + self.eps
        s = (r.detach() / z).detach()
        (z * s).sum().backward()
        return (a * a.grad - l * l.grad - h * h.grad).detach()

    # ── maxpool / avgpool ────────────────────────────────────────────────────

    def _lrp_maxpool(self, layer, a, r):
        a = a.detach().requires_grad_(True)
        z = layer(a) + self.eps
        s = (r.detach() / z).detach()
        (z * s).sum().backward()
        return (a * a.grad).detach()

    def _lrp_avgpool(self, layer, a_spatial, r_flat):
        a = a_spatial.detach().requires_grad_(True)
        z = torch.flatten(layer(a), 1) + self.eps
        s = (r_flat.detach() / z).detach()
        (z * s).sum().backward()
        return (a * a.grad).detach()

    # ── main call ────────────────────────────────────────────────────────────

    def __call__(self, x: torch.Tensor, class_idx: Optional[int] = None):
        self.model.eval()
        device = Config.DEVICE
        x = x.to(device)

        # Forward through features, store inputs
        acts = []
        a = x
        for layer in self._feature_layers:
            acts.append(a.detach())
            a = layer(a)
        feat_out = a.detach()

        # Forward through avgpool + flatten
        a_pooled = self.model.avgpool(feat_out)
        a_flat   = torch.flatten(a_pooled, 1)

        # Forward through classifier — skip Dropout, store Linear inputs
        linear_inputs  = []
        linear_layers  = []
        a_in = a_flat
        with torch.no_grad():
            for layer in self._classifier_layers:
                if isinstance(layer, nn.Dropout):
                    continue
                if isinstance(layer, nn.Linear):
                    linear_inputs.append(a_in.detach())
                    linear_layers.append(layer)
                a_in = layer(a_in)
        logits = a_in

        if class_idx is None:
            class_idx = logits.argmax(dim=1).item()

        # ── Relevance init: raw logit ────────────────────────────────────────
        r = torch.zeros_like(logits)
        r[0, class_idx] = logits[0, class_idx].detach()

        # ── Backprop through FC layers: all use ε-rule ───────────────────────
        for a_in, layer in zip(reversed(linear_inputs), reversed(linear_layers)):
            r = self._lrp_eps(layer, a_in, r)

        # ── Propagate through avgpool ────────────────────────────────────────
        r = self._lrp_avgpool(self.model.avgpool, feat_out, r)

        # ── Backprop through conv: composite z^B / α1β0 / ε ─────────────────
        for idx in reversed(range(len(self._feature_layers))):
            layer = self._feature_layers[idx]
            a_in  = acts[idx]
            if isinstance(layer, nn.Conv2d):
                if idx == 0:
                    r = self._lrp_zb(layer, a_in, r)
                elif idx <= self.LOWER_UPPER_BOUNDARY:
                    r = self._lrp_alpha1beta0(layer, a_in, r)
                else:
                    r = self._lrp_eps(layer, a_in, r)
            elif isinstance(layer, nn.MaxPool2d):
                r = self._lrp_maxpool(layer, a_in, r)
            # ReLU: pass-through

        # ── Aggregate and normalise ──────────────────────────────────────────
        R = r.squeeze(0).sum(0).cpu().numpy()
        R = np.maximum(R, 0)
        if R.max() > 0:
            R /= R.max()
        return R, class_idx


# ─────────────────────────────────────────────
# 8. VISUALISATION
# ─────────────────────────────────────────────

def denormalise(tensor: torch.Tensor) -> np.ndarray:
    mean = np.array([0.485, 0.456, 0.406])
    std  = np.array([0.229, 0.224, 0.225])
    img  = tensor.squeeze(0).permute(1, 2, 0).cpu().numpy()
    img  = std * img + mean
    img  = np.clip(img, 0, 1)
    return (img * 255).astype(np.uint8)


def overlay_heatmap(image_rgb: np.ndarray, heatmap: np.ndarray,
                    alpha: float = 0.45, colormap=cv2.COLORMAP_JET) -> np.ndarray:
    hm_resized = cv2.resize(heatmap, (image_rgb.shape[1], image_rgb.shape[0]))
    hm_color   = cv2.applyColorMap(np.uint8(255 * hm_resized), colormap)
    hm_color   = cv2.cvtColor(hm_color, cv2.COLOR_BGR2RGB)
    overlay    = np.uint8(alpha * hm_color + (1 - alpha) * image_rgb)
    return overlay


def visualise_explanations(model: nn.Module,
                            image_path: str,
                            true_label: Optional[int] = None,
                            save_path: Optional[str] = None):
    device = Config.DEVICE
    model  = model.to(device).eval()

    tfm   = get_transforms("val")
    img   = Image.open(image_path).convert("RGB")
    x     = tfm(img).unsqueeze(0)
    img_np = denormalise(x)

    gcam              = GradCAM(model, target_layer=model.features[26])
    gradcam_map, pred = gcam(x.clone())

    lrp_explainer = LRP(model)
    lrp_map, _    = lrp_explainer(x.clone(), class_idx=pred)

    gradcam_overlay = overlay_heatmap(img_np, gradcam_map, colormap=cv2.COLORMAP_JET)
    lrp_overlay     = overlay_heatmap(img_np, lrp_map,     colormap=cv2.COLORMAP_HOT)

    with torch.no_grad():
        logits_np = model(x.to(device))
        probs     = torch.softmax(logits_np, dim=1).squeeze().cpu().numpy()
    confidence = probs[pred] * 100.0

    pred_name = Config.CLASS_NAMES[pred]
    true_name = Config.CLASS_NAMES[true_label] if true_label is not None else "N/A"
    correct   = (pred == true_label) if true_label is not None else None
    tick      = "✓" if correct else ("✗" if correct is not None else "")
    color     = "green" if correct else ("red" if correct is not None else "black")

    title = (f"VGG16  |  Predicted: {pred_name} ({confidence:.1f}%)  "
             f"|  True: {true_name}  {tick}")

    fig, axes = plt.subplots(1, 4, figsize=(20, 5))
    fig.suptitle(title, fontsize=13, fontweight="bold", color=color)

    axes[0].imshow(img_np);          axes[0].set_title("Original",          fontsize=11)
    axes[1].imshow(gradcam_overlay); axes[1].set_title("GradCAM",           fontsize=11)
    axes[2].imshow(lrp_overlay);     axes[2].set_title("LRP",               fontsize=11)
    axes[3].imshow(np.hstack([gradcam_map, lrp_map]), cmap="hot", vmin=0, vmax=1)
    axes[3].set_title("GradCAM | LRP (raw heatmaps)", fontsize=11)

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
        print(f"Saved to {save_path}")
    else:
        plt.show()
    plt.close()
    return gradcam_map, lrp_map, pred


def plot_training_history(history: dict, save_path: Optional[str] = None):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
    ax1.plot(history["train_loss"], label="Train")
    ax1.plot(history["val_loss"],   label="Val")
    ax1.set_title("Loss"); ax1.set_xlabel("Epoch"); ax1.legend()
    ax2.plot(history["train_acc"], label="Train")
    ax2.plot(history["val_acc"],   label="Val")
    ax2.set_title("Accuracy"); ax2.set_xlabel("Epoch"); ax2.legend()
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
    else:
        plt.show()
    plt.close()


# ─────────────────────────────────────────────
# 9. METRICS EVALUATION
# ─────────────────────────────────────────────

@torch.no_grad()
def evaluate_with_metrics(model: nn.Module,
                           test_root: str,
                           save_table_path: str = "vgg16_metrics_table.png",
                           batch_size: int = Config.BATCH_SIZE) -> dict:
    device   = Config.DEVICE
    model    = model.to(device).eval()

    dataset  = FERDataset(test_root, split="test")
    loader   = DataLoader(dataset, batch_size=batch_size,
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

    header = f"\n{'─'*70}\n  VGG16-FER  ·  Test-Set Performance  ·  Overall Accuracy: {overall_acc*100:.2f}%\n{'─'*70}"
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
        model_name   = "VGG16",
        class_names  = Config.CLASS_NAMES,
        precision    = precision,
        recall       = recall,
        f1           = f1,
        per_cls_acc  = per_cls_acc,
        support      = support,
        overall_acc  = overall_acc,
        macro        = (macro_p, macro_r, macro_f1),
        weighted     = (weight_p, weight_r, weight_f1),
        save_path    = save_table_path,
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
    n = len(class_names)
    row_labels = class_names + ["Macro Avg", "Weighted Avg"]
    col_labels = ["Precision (%)", "Recall (%)", "F1-Score (%)", "Accuracy (%)", "Support"]

    prec_vals   = list(precision * 100)   + [macro[0]*100,    weighted[0]*100]
    rec_vals    = list(recall   * 100)    + [macro[1]*100,    weighted[1]*100]
    f1_vals     = list(f1       * 100)    + [macro[2]*100,    weighted[2]*100]
    acc_vals    = list(per_cls_acc * 100) + [float("nan"),    float("nan")]
    sup_vals    = list(support.astype(int)) + ["—", "—"]

    cell_text = []
    for i in range(len(row_labels)):
        row = [
            f"{prec_vals[i]:.2f}" if not (isinstance(prec_vals[i], float) and np.isnan(prec_vals[i])) else "—",
            f"{rec_vals[i]:.2f}"  if not (isinstance(rec_vals[i],  float) and np.isnan(rec_vals[i]))  else "—",
            f"{f1_vals[i]:.2f}"   if not (isinstance(f1_vals[i],   float) and np.isnan(f1_vals[i]))   else "—",
            f"{acc_vals[i]:.2f}"  if not (isinstance(acc_vals[i],  float) and np.isnan(acc_vals[i]))  else "—",
            str(sup_vals[i]),
        ]
        cell_text.append(row)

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

    title = (f"{model_name}  —  Per-Class Precision / Recall / F1 / Accuracy\n"
             f"Overall Test Accuracy: {overall_acc*100:.2f}%")
    ax.set_title(title, fontsize=13, fontweight="bold", pad=16)

    plt.tight_layout()
    plt.savefig(save_path, dpi=180, bbox_inches="tight")
    print(f"Metrics table saved → {save_path}")
    plt.close()


# ─────────────────────────────────────────────
# 10. BATCH EXPLANATION EVALUATION
# ─────────────────────────────────────────────

def evaluate_explanations(model: nn.Module, image_paths: List[str],
                           labels: List[int], output_dir: str = "explanations"):
    os.makedirs(output_dir, exist_ok=True)
    for i, (path, label) in enumerate(zip(image_paths, labels)):
        save = os.path.join(output_dir, f"explanation_{i:04d}.png")
        visualise_explanations(model, path, true_label=label, save_path=save)
    print(f"Saved {len(image_paths)} explanation figures to '{output_dir}/'")


# ─────────────────────────────────────────────
# 11. ENTRY POINT
# ─────────────────────────────────────────────

def main():
    print(f"Device: {Config.DEVICE}")
    if Config.DEVICE == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}  |  "
              f"VRAM: {torch.cuda.get_device_properties(0).total_mem / 1e9:.1f} GB  |  "
              f"AMP: {Config.USE_AMP}")
    else:
        print("⚠  CUDA not available — running on CPU.")
        print(f"   torch version: {torch.__version__}")
    print(f"Classes: {Config.CLASS_NAMES}\n")

    model = VGG16FER(num_classes=Config.NUM_CLASSES, pretrained=Config.PRETRAINED)
    model = model.to(Config.DEVICE)
    total_params = sum(p.numel() for p in model.parameters())
    print(f"VGG16-FER  |  Parameters: {total_params:,}")

    dummy = torch.randn(2, 3, Config.IMG_SIZE, Config.IMG_SIZE).to(Config.DEVICE)
    out   = model(dummy)
    assert out.shape == (2, Config.NUM_CLASSES), "Forward pass shape mismatch!"
    print(f"Forward pass ✔  Output shape: {out.shape}\n")

    gcam        = GradCAM(model, target_layer=model.features[26])
    sample_x    = torch.randn(1, 3, Config.IMG_SIZE, Config.IMG_SIZE).to(Config.DEVICE)
    gcam_map, c = gcam(sample_x)
    print(f"GradCAM ✔  Heatmap shape: {gcam_map.shape}  Predicted class: {Config.CLASS_NAMES[c]}")

    lrp_explainer = LRP(model)
    lrp_map, c2   = lrp_explainer(sample_x)
    print(f"LRP     ✔  Relevance shape: {lrp_map.shape}  Predicted class: {Config.CLASS_NAMES[c2]}\n")

    # ── TRAINING — uncomment to retrain ──
    # train_ds     = FERDataset(".", split="train")
    # val_ds       = FERDataset(".", split="test")
    # train_loader = DataLoader(train_ds, batch_size=Config.BATCH_SIZE, shuffle=True,  num_workers=4, pin_memory=True)
    # val_loader   = DataLoader(val_ds,   batch_size=Config.BATCH_SIZE, shuffle=False, num_workers=4, pin_memory=True)
    # history      = train(model, train_loader, val_loader)
    # plot_training_history(history, save_path="training_curves.png")

    # ── LOAD BEST WEIGHTS ──
    model.load_state_dict(torch.load("best_vgg16_fer.pth", map_location=Config.DEVICE))
    model = model.to(Config.DEVICE)

    # ── METRICS TABLE ──
    TEST_ROOT = r"C:\Users\bhard\Desktop\research_paper"
    evaluate_with_metrics(
        model,
        test_root        = TEST_ROOT,
        save_table_path  = "vgg16_metrics_table.png",
    )

    # ── XAI FIGURES ──
    test_samples = [
        (r"C:\Users\bhard\Desktop\research_paper\test\angry",    0),
        (r"C:\Users\bhard\Desktop\research_paper\test\disgust",  1),
        (r"C:\Users\bhard\Desktop\research_paper\test\fear",     2),
        (r"C:\Users\bhard\Desktop\research_paper\test\happy",    3),
        (r"C:\Users\bhard\Desktop\research_paper\test\neutral",  4),
        (r"C:\Users\bhard\Desktop\research_paper\test\sad",      5),
        (r"C:\Users\bhard\Desktop\research_paper\test\surprise", 6),
    ]

    os.makedirs("paper_figures", exist_ok=True)
    for class_dir, label in test_samples:
        images = [f for f in os.listdir(class_dir) if f.lower().endswith((".jpg", ".png", ".jpeg"))]
        if not images:
            continue
        img_path  = os.path.join(class_dir, images[0])
        save_path = f"paper_figures/{Config.CLASS_NAMES[label].lower()}_explanation.png"
        visualise_explanations(model, img_path, true_label=label, save_path=save_path)

    print("\nAll 7 emotion explanation figures saved to paper_figures/")
    print("Metrics table saved to vgg16_metrics_table.png")
    print("All checks passed. Model ready for XAI analysis.")


if __name__ == "__main__":
    main()
