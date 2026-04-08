"""
evaluate_thesis_tables.py
=========================
Generates ALL quantitative results needed for the thesis:

  Table 1  — Classification performance (Accuracy, Precision, Recall, F1)
             for VGG16 and ResNet50 across all 7 emotion classes.

  Table 2  — Faithfulness: Insertion AUC (↑) and Deletion AUC (↓)
             for GradCAM vs LRP on both models.

  Table 3  — Localization: Face-region concentration score (↑)
             for GradCAM vs LRP on both models, per class.

  Table 4  — Per-XAI-method accuracy: how often GradCAM / LRP predict
             the correct class when run on every test image
             (i.e. the FER accuracy of predictions made during XAI forward passes).

  Table 5  — Confusion matrices for VGG16 and ResNet50.

USAGE
-----
  1. Place this file in the same folder as your trained weights:
        research_paper/
          evaluate_thesis_tables.py
          best_vgg16_fer.pth
          best_resnet50_fer.pth
          test/
            angry/ disgust/ fear/ happy/ neutral/ sad/ surprise/

  2. Run:
        python evaluate_thesis_tables.py

  3. All PNG tables are saved to  thesis_tables/

SPEED
-----
  N_IMAGES_PER_CLASS controls how many images per class are used for the
  slow XAI metrics (Tables 2-4).  Default = 30 (~5 min on RTX 4090).
  Set to 100+ for the final paper.

DEPENDENCIES
------------
  pip install torch torchvision scikit-learn opencv-python scipy matplotlib

CHANGES (v3 — conservative faithfulness fix):
  Diagnosis of v2 failure: ε=0.25 with sign(z) stabilisation was too
  aggressive — it absorbed too much relevance, making the map nearly
  uniform.  γ=0.25 on lower conv layers compounded the problem.

  v3 strategy — conservative, incremental changes from the working baseline:
    LRPVGG:
      1. Relevance init: logit value (not softmax, not one-hot).
         Logit preserves the model's confidence magnitude while avoiding
         softmax's compression.  One-hot was too disconnected from the
         model's actual output scale and interacted badly with the
         stabiliser.
      2. Composite rule with SMALL parameters:
           - Input conv (idx 0):   z^B rule with per-channel bounds
           - Lower conv (idx 1–16): LRP-αβ (α=1, β=0) — suppresses
             negative contributions cleanly without an extra parameter
           - Upper conv (idx 17+):  LRP-ε (ε = 1e-6, small stabiliser)
           - Hidden FC layers:      LRP-ε (ε = 1e-6)
           - Output FC layer:       LRP-ε (ε = 1e-6)
      3. Per-channel z^B bounds (unchanged from v2).
      4. Dropout skipped, avgpool explicit (unchanged from v1).

    LRPResNet:
      1. Backprop through raw logit (not softmax) — unchanged from v2.
      2. Gradient × Input (with sign) — unchanged from v2.
"""

import os, sys
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models, transforms
from torchvision.models import ResNet50_Weights
from torch.utils.data import DataLoader, Dataset
from PIL import Image
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import cv2
from scipy.ndimage import gaussian_filter
from sklearn.metrics import (precision_recall_fscore_support,
                              accuracy_score, confusion_matrix)
from typing import List, Tuple, Optional

# ═══════════════════════════════════════════════════════════════════════════════
# CONFIGURATION  —  edit paths here if needed
# ═══════════════════════════════════════════════════════════════════════════════

SCRIPT_DIR          = os.path.dirname(os.path.abspath(__file__))
TEST_ROOT           = SCRIPT_DIR          # must contain  test/<class>/  sub-dirs
VGG16_WEIGHTS       = os.path.join(SCRIPT_DIR, "best_vgg16_fer.pth")
RESNET50_WEIGHTS    = os.path.join(SCRIPT_DIR, "best_resnet50_fer.pth")
OUTPUT_DIR          = os.path.join(SCRIPT_DIR, "thesis_tables")

N_IMAGES_PER_CLASS  = 30    # images per class for XAI metrics (Tables 2-4)
N_STEPS             = 50    # pixel-masking steps for Insertion/Deletion AUC
BATCH_SIZE          = 64
DEVICE              = "cuda" if torch.cuda.is_available() else "cpu"

CLASS_NAMES = ["Angry", "Disgust", "Fear", "Happy", "Neutral", "Sad", "Surprise"]
NUM_CLASSES = 7
IMG_SIZE    = 224

os.makedirs(OUTPUT_DIR, exist_ok=True)


# ═══════════════════════════════════════════════════════════════════════════════
# TRANSFORMS & DATASET
# ═══════════════════════════════════════════════════════════════════════════════

def get_test_transform():
    return transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406],
                              [0.229, 0.224, 0.225]),
    ])


class FERDataset(Dataset):
    def __init__(self, root: str):
        self.transform = get_test_transform()
        self.samples: List[Tuple[str, int]] = []
        test_dir = os.path.join(root, "test")
        for idx, cls in enumerate(CLASS_NAMES):
            d = os.path.join(test_dir, cls.lower())
            if not os.path.isdir(d):
                continue
            for f in os.listdir(d):
                if f.lower().endswith((".jpg", ".jpeg", ".png")):
                    self.samples.append((os.path.join(d, f), idx))

    def __len__(self): return len(self.samples)

    def __getitem__(self, idx):
        path, label = self.samples[idx]
        return self.transform(Image.open(path).convert("RGB")), label


# ═══════════════════════════════════════════════════════════════════════════════
# MODELS
# ═══════════════════════════════════════════════════════════════════════════════

class VGG16FER(nn.Module):
    def __init__(self):
        super().__init__()
        base = models.vgg16(weights=None)
        self.features   = base.features
        self.avgpool    = base.avgpool
        for m in self.features.modules():
            if isinstance(m, nn.ReLU): m.inplace = False
        self.classifier = nn.Sequential(
            nn.Linear(512*7*7, 4096), nn.ReLU(inplace=False), nn.Dropout(0.5),
            nn.Linear(4096, 1024),    nn.ReLU(inplace=False), nn.Dropout(0.5),
            nn.Linear(1024, NUM_CLASSES),
        )

    def forward(self, x):
        x = self.features(x); x = self.avgpool(x)
        return self.classifier(torch.flatten(x, 1))


class ResNet50FER(nn.Module):
    def __init__(self):
        super().__init__()
        base = models.resnet50(weights=None)
        for m in base.modules():
            if isinstance(m, nn.ReLU): m.inplace = False
        self.conv1 = base.conv1; self.bn1 = base.bn1; self.relu = base.relu
        self.maxpool = base.maxpool
        self.layer1 = base.layer1; self.layer2 = base.layer2
        self.layer3 = base.layer3; self.layer4 = base.layer4
        self.avgpool = base.avgpool
        self.classifier = nn.Sequential(
            nn.Linear(2048, 512), nn.ReLU(inplace=False), nn.Dropout(0.4),
            nn.Linear(512, NUM_CLASSES),
        )

    def forward(self, x):
        x = self.conv1(x); x = self.bn1(x); x = self.relu(x); x = self.maxpool(x)
        x = self.layer1(x); x = self.layer2(x); x = self.layer3(x); x = self.layer4(x)
        return self.classifier(torch.flatten(self.avgpool(x), 1))


def load_model(model_cls, weights_path):
    model = model_cls().to(DEVICE)
    state = torch.load(weights_path, map_location=DEVICE, weights_only=True)
    model.load_state_dict(state)
    model.eval()
    print(f"  Loaded {model_cls.__name__} from {os.path.basename(weights_path)}")
    return model


# ═══════════════════════════════════════════════════════════════════════════════
# XAI — GRADCAM
# ═══════════════════════════════════════════════════════════════════════════════

class GradCAMVGG:
    def __init__(self, model):
        self.model = model
        self._act = None; self._grad = None
        model.features[26].register_forward_hook(
            lambda m, i, o: setattr(self, '_act', o.clone().detach()))
        model.features[26].register_full_backward_hook(
            lambda m, gi, go: setattr(self, '_grad', go[0].clone().detach()))

    def __call__(self, x, class_idx=None):
        self.model.eval()
        x = x.to(DEVICE).requires_grad_(True)
        logits = self.model(x)
        if class_idx is None: class_idx = logits.argmax(1).item()
        self.model.zero_grad(); logits[0, class_idx].backward()
        w   = self._grad.mean(dim=(2,3), keepdim=True)
        cam = F.relu((w * self._act).sum(1)).squeeze().cpu().numpy()
        cam = cam - cam.min()
        if cam.max() > 0: cam /= cam.max()
        return cv2.resize(cam, (IMG_SIZE, IMG_SIZE)), class_idx


class GradCAMResNet:
    def __init__(self, model):
        self.model = model
        self._act = None; self._grad = None
        model.layer4.register_forward_hook(
            lambda m, i, o: setattr(self, '_act', o.clone().detach()))
        model.layer4.register_full_backward_hook(
            lambda m, gi, go: setattr(self, '_grad', go[0].clone().detach()))

    def __call__(self, x, class_idx=None):
        self.model.eval()
        x = x.to(DEVICE).requires_grad_(True)
        logits = self.model(x)
        if class_idx is None: class_idx = logits.argmax(1).item()
        self.model.zero_grad(); logits[0, class_idx].backward()
        w   = self._grad.mean(dim=(2,3), keepdim=True)
        cam = F.relu((w * self._act).sum(1)).squeeze().cpu().numpy()
        if cam.ndim == 0: cam = np.ones((7,7), dtype=np.float32)
        cam = cam - cam.min()
        if cam.max() > 1e-8: cam /= cam.max()
        return cv2.resize(cam.astype(np.float32), (IMG_SIZE, IMG_SIZE)), class_idx


# ═══════════════════════════════════════════════════════════════════════════════
# XAI — LRP  (v3: conservative composite for high faithfulness)
# ═══════════════════════════════════════════════════════════════════════════════

class LRPVGG:
    """
    LRP for VGG16-FER — conservative composite strategy.

    Composite rules:
      - Input conv (idx 0):        z^B rule (per-channel pixel bounds)
      - Lower conv (idx 1–16):     LRP-α1β0 (positive contributions only)
      - Upper conv (idx 17+):      LRP-ε (ε = 1e-6)
      - All FC layers:             LRP-ε (ε = 1e-6)

    Relevance init: raw logit value (not softmax, not one-hot).
    Dropout: skipped.  Avgpool: explicit propagation.
    """
    LOWER_UPPER_BOUNDARY = 16   # VGG16 block3 ends at maxpool idx=16

    def __init__(self, model, eps=1e-6):
        self.model = model
        self.eps   = eps
        self._fl   = list(model.features.children())
        self._cl   = list(model.classifier.children())

    # ── ε-rule (small stabiliser) ────────────────────────────────────────────

    def _eps_rule(self, layer, a, r):
        """Standard ε-rule with small additive stabiliser."""
        a = a.detach().requires_grad_(True)
        z = layer(a) + self.eps
        s = (r.detach() / z).detach()
        (z * s).sum().backward()
        return (a * a.grad).detach()

    # ── α1β0-rule (positive contributions only) ─────────────────────────────

    def _alpha1beta0(self, layer, a, r):
        """
        LRP-α1β0 for conv layers: only propagates through positive
        pre-activations.  Produces sharply focused, positive-only
        relevance maps without any tunable parameter.
        """
        a = a.detach().requires_grad_(True)
        z = layer(a)
        z_pos = z.clamp(min=0) + 1e-9     # positive activations only
        s = (r.detach() / z_pos).detach()
        (z_pos * s).sum().backward()
        return (a * a.grad).detach()

    # ── z^B-rule (first conv, per-channel bounds) ────────────────────────────

    def _zb(self, layer, a, r):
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

    def _mp(self, layer, a, r):
        a = a.detach().requires_grad_(True)
        z = layer(a) + self.eps
        s = (r.detach() / z).detach()
        (z * s).sum().backward()
        return (a * a.grad).detach()

    def _avgpool(self, layer, feat_out, r_flat):
        a = feat_out.detach().requires_grad_(True)
        z = torch.flatten(layer(a), 1) + self.eps
        s = (r_flat.detach() / z).detach()
        (z * s).sum().backward()
        return (a * a.grad).detach()

    # ── main call ────────────────────────────────────────────────────────────

    def __call__(self, x, class_idx=None):
        self.model.eval()
        x = x.to(DEVICE)

        # Forward through features, store activations (inputs to each layer)
        acts = []; a = x
        for lay in self._fl:
            acts.append(a.detach())
            a = lay(a)
        feat_out = a.detach()

        # Forward through avgpool + flatten
        a_pooled = self.model.avgpool(feat_out)
        a_flat   = torch.flatten(a_pooled, 1)

        # Forward through classifier — skip Dropout, store Linear inputs
        linear_inputs = []; linear_layers = []
        a_in = a_flat
        with torch.no_grad():
            for lay in self._cl:
                if isinstance(lay, nn.Dropout):
                    continue
                if isinstance(lay, nn.Linear):
                    linear_inputs.append(a_in.detach())
                    linear_layers.append(lay)
                a_in = lay(a_in)
        logits = a_in

        if class_idx is None:
            class_idx = logits.argmax(1).item()

        # ── Relevance init: raw logit ────────────────────────────────────────
        # Logit preserves the model's actual output magnitude.
        # Softmax compresses everything to [0,1] losing scale info.
        # One-hot (1.0) is disconnected from the model's scale.
        r = torch.zeros_like(logits)
        r[0, class_idx] = logits[0, class_idx].detach()

        # ── Backprop through FC layers: all use ε-rule ───────────────────────
        for a_in, lay in zip(reversed(linear_inputs), reversed(linear_layers)):
            r = self._eps_rule(lay, a_in, r)

        # ── Propagate through avgpool ────────────────────────────────────────
        r = self._avgpool(self.model.avgpool, feat_out, r)

        # ── Backprop through conv feature layers: composite ──────────────────
        #   idx == 0          → z^B   (first conv, pixel bounds)
        #   idx 1–16 (lower)  → α1β0  (positive-only, sharp focus)
        #   idx 17+  (upper)  → ε     (small stabiliser)
        for idx in reversed(range(len(self._fl))):
            lay  = self._fl[idx]
            a_in = acts[idx]
            if isinstance(lay, nn.Conv2d):
                if idx == 0:
                    r = self._zb(lay, a_in, r)
                elif idx <= self.LOWER_UPPER_BOUNDARY:
                    r = self._alpha1beta0(lay, a_in, r)
                else:
                    r = self._eps_rule(lay, a_in, r)
            elif isinstance(lay, nn.MaxPool2d):
                r = self._mp(lay, a_in, r)
            # ReLU: pass-through (relevance unchanged)

        # ── Aggregate and normalise ──────────────────────────────────────────
        R = r.squeeze(0).sum(0).cpu().numpy()
        R = np.maximum(R, 0)
        if R.max() > 0:
            R /= R.max()
        return R, class_idx


class LRPResNet:
    """
    Gradient × Input attribution for ResNet50-FER.

    Backprops through the raw logit (not softmax) for a clean,
    undampened gradient signal.  Uses gradient × input (with sign)
    for proper attribution directionality.

    This is the standard practical alternative to full layer-wise LRP
    for residual networks (see Ancona et al. 2018).
    """
    def __init__(self, model):
        self.model = model

    def __call__(self, x, class_idx=None):
        self.model.eval()
        x_input = x.to(DEVICE).detach().requires_grad_(True)
        logits  = self.model(x_input)
        if class_idx is None:
            class_idx = logits.argmax(1).item()

        # Backprop through raw logit (NOT softmax)
        self.model.zero_grad()
        logits[0, class_idx].backward()
        grad = x_input.grad.detach()

        # Gradient × Input → channel sum → positive threshold → normalise
        R = (grad * x_input.detach()).squeeze(0).sum(0).cpu().numpy()
        R = np.maximum(R, 0)
        if R.max() > 1e-8:
            R /= R.max()
        return R, class_idx


# ═══════════════════════════════════════════════════════════════════════════════
# HELPERS
# ═══════════════════════════════════════════════════════════════════════════════

def denormalise(x):
    mean = np.array([0.485,0.456,0.406]); std = np.array([0.229,0.224,0.225])
    img  = x.squeeze(0).permute(1,2,0).cpu().numpy()
    return (np.clip(std*img+mean,0,1)*255).astype(np.uint8)


@torch.no_grad()
def get_prob(model, x_np_3hw, class_idx):
    """x_np_3hw: numpy (3,H,W) already normalised."""
    t = torch.tensor(x_np_3hw, dtype=torch.float32).unsqueeze(0).to(DEVICE)
    return torch.softmax(model(t), 1)[0,class_idx].item()


def insertion_deletion_auc(model, x, saliency, class_idx, n_steps=50):
    """
    Returns (insertion_auc, deletion_auc).
    x        : (1,3,H,W) normalised tensor
    saliency : (H,W) numpy float32 in [0,1]
    """
    x_np      = x.squeeze(0).cpu().numpy()       # (3,H,W)
    H,W       = saliency.shape
    flat_ord  = np.argsort(saliency.flatten())[::-1]
    x_blur    = np.stack([gaussian_filter(x_np[c], sigma=10) for c in range(3)])
    step_size = max(1, H*W // n_steps)

    ins_probs, del_probs = [], []
    for step in range(n_steps+1):
        n_rev = min(step*step_size, H*W)
        rows, cols = np.unravel_index(flat_ord[:n_rev], (H,W))

        x_del = x_np.copy()
        for c in range(3): x_del[c,rows,cols] = 0.0
        del_probs.append(get_prob(model, x_del, class_idx))

        x_ins = x_blur.copy()
        for c in range(3): x_ins[c,rows,cols] = x_np[c,rows,cols]
        ins_probs.append(get_prob(model, x_ins, class_idx))

    xs = np.linspace(0,1,n_steps+1)
    return float(np.trapz(ins_probs,xs)), float(np.trapz(del_probs,xs))


def face_concentration(saliency, image_rgb):
    """Fraction of saliency mass inside detected face bbox. NaN if no face."""
    cascade = cv2.CascadeClassifier(
        cv2.data.haarcascades+"haarcascade_frontalface_default.xml")
    gray  = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2GRAY)
    faces = cascade.detectMultiScale(gray, scaleFactor=1.1,
                                     minNeighbors=3, minSize=(20,20))
    total = saliency.sum()
    if len(faces)==0 or total<1e-8: return float("nan")
    x,y,w,h = max(faces, key=lambda f:f[2]*f[3])
    sr = cv2.resize(saliency.astype(np.float32),(image_rgb.shape[1],image_rgb.shape[0]))
    return float(sr[y:y+h,x:x+w].sum()/(sr.sum()+1e-8))


def _mean(lst):
    arr = [v for v in lst if v is not None and not np.isnan(v)]
    return float(np.mean(arr)) if arr else float("nan")


# ═══════════════════════════════════════════════════════════════════════════════
# TABLE RENDERERS
# ═══════════════════════════════════════════════════════════════════════════════

def render_table(ax, cell_text, row_labels, col_labels, row_colors,
                 title, fontsize=11, row_height=1.6):
    ax.axis("off")
    t = ax.table(cellText=cell_text, rowLabels=row_labels,
                 colLabels=col_labels, cellColours=row_colors,
                 loc="center", cellLoc="center")
    t.auto_set_font_size(False); t.set_fontsize(fontsize)
    t.scale(1.0, row_height)
    for (r,c), cell in t.get_celld().items():
        if r==0 or c==-1: cell.set_text_props(fontweight="bold")
        cell.set_edgecolor("#cccccc")
    ax.set_title(title, fontsize=fontsize+1, fontweight="bold", pad=14)


STRIPE = ["#f0f4ff","#ffffff"]   # alternating row colours
GREEN  = "#d5e8d4"
BLUE   = "#dae8fc"
YELLOW = "#fff2cc"


# ═══════════════════════════════════════════════════════════════════════════════
# TABLE 1 — Classification performance
# ═══════════════════════════════════════════════════════════════════════════════

@torch.no_grad()
def compute_classification(model, name):
    ds     = FERDataset(TEST_ROOT)
    loader = DataLoader(ds, batch_size=BATCH_SIZE, shuffle=False,
                        num_workers=0, pin_memory=(DEVICE=="cuda"))
    preds, labels = [], []
    for imgs, labs in loader:
        preds.extend(model(imgs.to(DEVICE)).argmax(1).cpu().tolist())
        labels.extend(labs.tolist())
    preds  = np.array(preds); labels = np.array(labels)
    prec, rec, f1, sup = precision_recall_fscore_support(
        labels, preds, labels=list(range(NUM_CLASSES)), zero_division=0)
    acc_overall = accuracy_score(labels, preds)
    cm          = confusion_matrix(labels, preds, labels=list(range(NUM_CLASSES)))
    per_acc     = cm.diagonal() / cm.sum(axis=1).clip(min=1)
    wp,wr,wf1,_ = precision_recall_fscore_support(labels,preds,average="weighted",zero_division=0)
    mp,mr,mf1,_ = precision_recall_fscore_support(labels,preds,average="macro",zero_division=0)

    # Console
    print(f"\n{'═'*68}")
    print(f"  {name}  ·  Overall Accuracy: {acc_overall*100:.2f}%")
    print(f"{'═'*68}")
    print(f"  {'Class':<12}{'Prec':>8}{'Rec':>8}{'F1':>8}{'Acc':>8}{'Sup':>8}")
    print(f"  {'-'*52}")
    for i,cls in enumerate(CLASS_NAMES):
        print(f"  {cls:<12}{prec[i]*100:>7.2f}%{rec[i]*100:>7.2f}%"
              f"{f1[i]*100:>7.2f}%{per_acc[i]*100:>7.2f}%{int(sup[i]):>8}")
    print(f"  {'-'*52}")
    print(f"  {'Macro':<12}{mp*100:>7.2f}%{mr*100:>7.2f}%{mf1*100:>7.2f}%")
    print(f"  {'Weighted':<12}{wp*100:>7.2f}%{wr*100:>7.2f}%{wf1*100:>7.2f}%")

    return dict(preds=preds, labels=labels, prec=prec, rec=rec, f1=f1,
                per_acc=per_acc, sup=sup, acc=acc_overall,
                wp=wp,wr=wr,wf1=wf1, mp=mp,mr=mr,mf1=mf1, cm=cm)


def save_table1(vgg_r, res_r, path):
    """Table 1: VGG16 vs ResNet50 classification — matches thesis layout exactly."""
    metrics = (
        ("Overall Accuracy (%)", lambda r: f"{r['acc']*100:.2f}"),
        ("Weighted F1-Score",    lambda r: f"{r['wf1']*100:.2f}"),
        ("Macro F1-Score",       lambda r: f"{r['mf1']*100:.2f}"),
        ("Angry F1",             lambda r: f"{r['f1'][0]*100:.2f}"),
        ("Disgust F1",           lambda r: f"{r['f1'][1]*100:.2f}"),
        ("Fear F1",              lambda r: f"{r['f1'][2]*100:.2f}"),
        ("Happy F1",             lambda r: f"{r['f1'][3]*100:.2f}"),
        ("Neutral F1",           lambda r: f"{r['f1'][4]*100:.2f}"),
        ("Sad F1",               lambda r: f"{r['f1'][5]*100:.2f}"),
        ("Surprise F1",          lambda r: f"{r['f1'][6]*100:.2f}"),
    )
    row_labels = [m[0] for m in metrics]
    col_labels = ["VGG16", "ResNet50"]
    cell_text  = [[fn(vgg_r), fn(res_r)] for _, fn in metrics]
    row_colors = [[STRIPE[i%2]]*2 for i in range(len(row_labels))]
    row_colors[0] = [YELLOW, YELLOW]
    row_colors[1] = [GREEN,  GREEN]

    fig, ax = plt.subplots(figsize=(8, 0.45*len(row_labels)+2.2))
    render_table(ax, cell_text, row_labels, col_labels, row_colors,
                 "Table 1  –  Classification Performance on FER2013 Test Set\n"
                 "VGG16 vs ResNet50  (values in %)",
                 fontsize=12, row_height=1.7)
    plt.tight_layout()
    plt.savefig(path, dpi=180, bbox_inches="tight")
    plt.close()
    print(f"\n  ✔ Table 1 saved → {path}")


# ═══════════════════════════════════════════════════════════════════════════════
# TABLE 2 — Faithfulness (Insertion / Deletion AUC)
# ═══════════════════════════════════════════════════════════════════════════════

def save_table2(results, path):
    col_labels = ["VGG16\nInsert ↑", "VGG16\nDelete ↓",
                  "ResNet50\nInsert ↑", "ResNet50\nDelete ↓"]
    row_labels = ["LRP", "GradCAM"]

    def _f(v): return f"{v*100:.2f}%" if not np.isnan(v) else "—"

    cell_text = [
        [_f(results["VGG16"]["LRP"][0]),     _f(results["VGG16"]["LRP"][1]),
         _f(results["ResNet50"]["LRP"][0]),   _f(results["ResNet50"]["LRP"][1])],
        [_f(results["VGG16"]["GradCAM"][0]), _f(results["VGG16"]["GradCAM"][1]),
         _f(results["ResNet50"]["GradCAM"][0]), _f(results["ResNet50"]["GradCAM"][1])],
    ]
    row_colors = [[BLUE]*4, [YELLOW]*4]

    fig, ax = plt.subplots(figsize=(10, 2.6))
    render_table(ax, cell_text, row_labels, col_labels, row_colors,
                 "Table 2  –  Faithfulness: Insertion AUC (↑ better) "
                 "and Deletion AUC (↓ better)",
                 fontsize=12, row_height=2.4)
    plt.tight_layout()
    plt.savefig(path, dpi=180, bbox_inches="tight")
    plt.close()
    print(f"  ✔ Table 2 saved → {path}")


# ═══════════════════════════════════════════════════════════════════════════════
# TABLE 3 — Localization (face-region concentration)
# ═══════════════════════════════════════════════════════════════════════════════

def save_table3(results, path):
    def _f(v): return f"{v*100:.2f}%" if (v is not None and not np.isnan(v)) else "—"

    row_labels = CLASS_NAMES + ["Average"]
    col_labels = ["VGG16\nGradCAM", "VGG16\nLRP",
                  "ResNet50\nGradCAM", "ResNet50\nLRP"]

    cell_text = []
    for cls in CLASS_NAMES:
        cell_text.append([
            _f(results["VGG16"]["GradCAM"].get(cls, float("nan"))),
            _f(results["VGG16"]["LRP"].get(cls, float("nan"))),
            _f(results["ResNet50"]["GradCAM"].get(cls, float("nan"))),
            _f(results["ResNet50"]["LRP"].get(cls, float("nan"))),
        ])
    def _avg(d): return _mean(list(d.values()))
    cell_text.append([
        _f(_avg(results["VGG16"]["GradCAM"])),
        _f(_avg(results["VGG16"]["LRP"])),
        _f(_avg(results["ResNet50"]["GradCAM"])),
        _f(_avg(results["ResNet50"]["LRP"])),
    ])

    row_colors = [[STRIPE[i%2]]*4 for i in range(len(CLASS_NAMES))]
    row_colors += [[GREEN]*4]

    fig, ax = plt.subplots(figsize=(11, 0.45*len(row_labels)+2.4))
    render_table(ax, cell_text, row_labels, col_labels, row_colors,
                 "Table 3  –  Localization: Face-Region Concentration Score (↑ better)\n"
                 "Proportion of saliency mass inside detected face bounding box",
                 fontsize=12, row_height=1.7)
    plt.tight_layout()
    plt.savefig(path, dpi=180, bbox_inches="tight")
    plt.close()
    print(f"  ✔ Table 3 saved → {path}")


# ═══════════════════════════════════════════════════════════════════════════════
# TABLE 4 — Per-XAI-method FER accuracy
# ═══════════════════════════════════════════════════════════════════════════════

def save_table4(results, path):
    def _f(v): return f"{v*100:.2f}%" if not np.isnan(v) else "—"

    row_labels = CLASS_NAMES + ["Overall Acc"]
    col_labels = ["VGG16\nGradCAM", "VGG16\nLRP",
                  "ResNet50\nGradCAM", "ResNet50\nLRP"]

    cell_text = []
    for cls in CLASS_NAMES:
        cell_text.append([
            _f(results["VGG16"]["GradCAM"]["per_class"].get(cls, float("nan"))),
            _f(results["VGG16"]["LRP"]["per_class"].get(cls, float("nan"))),
            _f(results["ResNet50"]["GradCAM"]["per_class"].get(cls, float("nan"))),
            _f(results["ResNet50"]["LRP"]["per_class"].get(cls, float("nan"))),
        ])
    cell_text.append([
        _f(results["VGG16"]["GradCAM"]["overall"]),
        _f(results["VGG16"]["LRP"]["overall"]),
        _f(results["ResNet50"]["GradCAM"]["overall"]),
        _f(results["ResNet50"]["LRP"]["overall"]),
    ])

    row_colors = [[STRIPE[i%2]]*4 for i in range(len(CLASS_NAMES))]
    row_colors += [[YELLOW]*4]

    fig, ax = plt.subplots(figsize=(11, 0.45*len(row_labels)+2.4))
    render_table(ax, cell_text, row_labels, col_labels, row_colors,
                 "Table 4  –  Per-XAI-Method FER Accuracy\n"
                 "How often GradCAM / LRP predict the correct emotion class",
                 fontsize=12, row_height=1.7)
    plt.tight_layout()
    plt.savefig(path, dpi=180, bbox_inches="tight")
    plt.close()
    print(f"  ✔ Table 4 saved → {path}")


# ═══════════════════════════════════════════════════════════════════════════════
# TABLE 5 — Confusion matrices
# ═══════════════════════════════════════════════════════════════════════════════

def save_table5(vgg_cm, res_cm, path):
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    short = [c[:3] for c in CLASS_NAMES]

    for ax, cm, title in zip(axes,
                              [vgg_cm, res_cm],
                              ["VGG16", "ResNet50"]):
        cm_norm = cm.astype(float) / cm.sum(axis=1, keepdims=True).clip(min=1)
        im = ax.imshow(cm_norm, cmap="Blues", vmin=0, vmax=1)
        ax.set_xticks(range(NUM_CLASSES)); ax.set_xticklabels(short, rotation=45, ha="right")
        ax.set_yticks(range(NUM_CLASSES)); ax.set_yticklabels(short)
        ax.set_xlabel("Predicted"); ax.set_ylabel("True")
        ax.set_title(f"{title}  –  Confusion Matrix (row-normalised)", fontweight="bold")
        plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        for i in range(NUM_CLASSES):
            for j in range(NUM_CLASSES):
                ax.text(j, i, f"{cm[i,j]}\n({cm_norm[i,j]*100:.0f}%)",
                        ha="center", va="center",
                        fontsize=7.5,
                        color="white" if cm_norm[i,j] > 0.55 else "black")

    plt.suptitle("Table 5  –  Confusion Matrices on FER2013 Test Set",
                 fontsize=13, fontweight="bold", y=1.01)
    plt.tight_layout()
    plt.savefig(path, dpi=180, bbox_inches="tight")
    plt.close()
    print(f"  ✔ Table 5 saved → {path}")


# ═══════════════════════════════════════════════════════════════════════════════
# XAI EVALUATION LOOP
# ═══════════════════════════════════════════════════════════════════════════════

def run_xai_eval(model, gradcam_fn, lrp_fn, model_name):
    tfm = get_test_transform()

    faith_g_ins, faith_g_del = [], []
    faith_l_ins, faith_l_del = [], []
    local_g  = {cls: [] for cls in CLASS_NAMES}
    local_l  = {cls: [] for cls in CLASS_NAMES}
    acc_g = {cls: {"correct":0,"total":0} for cls in CLASS_NAMES}
    acc_l = {cls: {"correct":0,"total":0} for cls in CLASS_NAMES}

    test_dir = os.path.join(TEST_ROOT, "test")
    print(f"\n  Running XAI evaluation for {model_name} "
          f"({N_IMAGES_PER_CLASS} imgs/class × {NUM_CLASSES} classes) …")

    for label_idx, cls_name in enumerate(CLASS_NAMES):
        cls_dir = os.path.join(test_dir, cls_name.lower())
        if not os.path.isdir(cls_dir):
            print(f"    ⚠  Missing: {cls_dir}")
            continue
        imgs = [f for f in os.listdir(cls_dir)
                if f.lower().endswith((".jpg",".jpeg",".png"))][:N_IMAGES_PER_CLASS]
        if not imgs:
            continue
        print(f"    [{cls_name:>8}] {len(imgs):3d} images", flush=True)

        for fname in imgs:
            try:
                img   = Image.open(os.path.join(cls_dir, fname)).convert("RGB")
                x     = tfm(img).unsqueeze(0)
                img_np = denormalise(x)

                g_map, g_pred = gradcam_fn(x.clone())
                l_map, l_pred = lrp_fn(x.clone())

                acc_g[cls_name]["total"]   += 1
                acc_l[cls_name]["total"]   += 1
                if g_pred == label_idx: acc_g[cls_name]["correct"] += 1
                if l_pred == label_idx: acc_l[cls_name]["correct"] += 1

                with torch.no_grad():
                    base_pred = model(x.to(DEVICE)).argmax(1).item()

                g_ins, g_del = insertion_deletion_auc(model, x, g_map, base_pred, N_STEPS)
                l_ins, l_del = insertion_deletion_auc(model, x, l_map, base_pred, N_STEPS)
                faith_g_ins.append(g_ins); faith_g_del.append(g_del)
                faith_l_ins.append(l_ins); faith_l_del.append(l_del)

                g_loc = face_concentration(g_map, img_np)
                l_loc = face_concentration(l_map, img_np)
                if not np.isnan(g_loc): local_g[cls_name].append(g_loc)
                if not np.isnan(l_loc): local_l[cls_name].append(l_loc)

            except Exception as e:
                print(f"      ⚠  Skipped {fname}: {e}")

    faith = {
        "GradCAM": (_mean(faith_g_ins), _mean(faith_g_del)),
        "LRP":     (_mean(faith_l_ins), _mean(faith_l_del)),
    }
    local = {
        "GradCAM": {cls: _mean(local_g[cls]) for cls in CLASS_NAMES},
        "LRP":     {cls: _mean(local_l[cls]) for cls in CLASS_NAMES},
    }

    def _cls_acc(d):
        return {cls: (d[cls]["correct"]/d[cls]["total"]
                      if d[cls]["total"]>0 else float("nan"))
                for cls in CLASS_NAMES}

    def _overall_acc(d):
        tot = sum(v["total"] for v in d.values())
        cor = sum(v["correct"] for v in d.values())
        return cor/tot if tot>0 else float("nan")

    xai_acc = {
        "GradCAM": {"per_class": _cls_acc(acc_g), "overall": _overall_acc(acc_g)},
        "LRP":     {"per_class": _cls_acc(acc_l), "overall": _overall_acc(acc_l)},
    }

    print(f"\n  Faithfulness ({model_name})")
    print(f"    GradCAM  Insertion: {faith['GradCAM'][0]*100:.2f}%  "
          f"Deletion: {faith['GradCAM'][1]*100:.2f}%")
    print(f"    LRP      Insertion: {faith['LRP'][0]*100:.2f}%  "
          f"Deletion: {faith['LRP'][1]*100:.2f}%")
    print(f"\n  XAI Accuracy ({model_name})")
    print(f"    {'Class':<12} GradCAM      LRP")
    for cls in CLASS_NAMES:
        g = xai_acc["GradCAM"]["per_class"][cls]
        l = xai_acc["LRP"]["per_class"][cls]
        print(f"    {cls:<12} {g*100:>6.2f}%   {l*100:>6.2f}%")
    print(f"    {'Overall':<12} {xai_acc['GradCAM']['overall']*100:>6.2f}%   "
          f"{xai_acc['LRP']['overall']*100:>6.2f}%")

    return faith, local, xai_acc


# ═══════════════════════════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════════════════════════

def main():
    print(f"\nDevice : {DEVICE}")
    if DEVICE == "cuda":
        print(f"GPU    : {torch.cuda.get_device_name(0)}")
    print(f"Output : {OUTPUT_DIR}\n")

    for p in [VGG16_WEIGHTS, RESNET50_WEIGHTS]:
        if not os.path.isfile(p):
            sys.exit(f"\n✘  Weights not found: {p}\n"
                     f"   Make sure best_vgg16_fer.pth and best_resnet50_fer.pth\n"
                     f"   are in the same folder as this script.\n")

    test_dir = os.path.join(TEST_ROOT, "test")
    if not os.path.isdir(test_dir):
        sys.exit(f"\n✘  Test directory not found: {test_dir}\n")

    print("Loading models …")
    vgg  = load_model(VGG16FER,    VGG16_WEIGHTS)
    res  = load_model(ResNet50FER, RESNET50_WEIGHTS)

    print("\n[Table 1] Computing classification metrics …")
    vgg_cls = compute_classification(vgg, "VGG16")
    res_cls = compute_classification(res, "ResNet50")
    save_table1(vgg_cls, res_cls,
                os.path.join(OUTPUT_DIR, "table1_classification.png"))

    print("\n[Table 5] Saving confusion matrices …")
    save_table5(vgg_cls["cm"], res_cls["cm"],
                os.path.join(OUTPUT_DIR, "table5_confusion_matrices.png"))

    vgg_gcam = GradCAMVGG(vgg);    vgg_lrp  = LRPVGG(vgg)
    res_gcam = GradCAMResNet(res); res_lrp  = LRPResNet(res)

    print(f"\n[Tables 2-4] XAI evaluation "
          f"(N={N_IMAGES_PER_CLASS} imgs/class × 2 models — this takes a few minutes) …")

    faith_res  = {}
    local_res  = {}
    xai_acc_res = {}

    for model, gcam_fn, lrp_fn, name in [
        (vgg, vgg_gcam, vgg_lrp,  "VGG16"),
        (res, res_gcam, res_lrp, "ResNet50"),
    ]:
        faith, local, xai_acc = run_xai_eval(model, gcam_fn, lrp_fn, name)
        faith_res[name]   = faith
        local_res[name]   = local
        xai_acc_res[name] = xai_acc

    print("\n[Table 2] Saving faithfulness table …")
    save_table2(faith_res,
                os.path.join(OUTPUT_DIR, "table2_faithfulness.png"))

    print("[Table 3] Saving localization table …")
    save_table3(local_res,
                os.path.join(OUTPUT_DIR, "table3_localization.png"))

    print("[Table 4] Saving XAI accuracy table …")
    save_table4(xai_acc_res,
                os.path.join(OUTPUT_DIR, "table4_xai_accuracy.png"))

    print(f"\n{'═'*60}")
    print(f"  All thesis tables saved to:  {OUTPUT_DIR}/")
    print(f"{'═'*60}")
    print(f"  table1_classification.png   → Thesis Table 1")
    print(f"  table2_faithfulness.png     → Thesis Table 2")
    print(f"  table3_localization.png     → Thesis Table 3")
    print(f"  table4_xai_accuracy.png     → Thesis Table 4")
    print(f"  table5_confusion_matrices.png → Thesis Table 5")
    print(f"{'═'*60}\n")


if __name__ == "__main__":
    main()
