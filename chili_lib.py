"""Shared image, training, and evaluation utilities for notebooks 03–06."""

import copy
import math
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from PIL import Image
from sklearn.metrics import accuracy_score, f1_score
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms as T

CLASSES = ["anthracnose", "cercospora", "leaf_curl", "healthy"]
C2I = {c: i for i, c in enumerate(CLASSES)}
IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


# Local image cache
def cache_resized(src_paths, dst_dir, size=256):
    """Cache resized images locally to reduce source-storage I/O.

    Return cached paths in the same order as src_paths.
    """
    dst_dir = Path(dst_dir)
    dst_dir.mkdir(parents=True, exist_ok=True)
    out = []
    for p in src_paths:
        p = Path(p)
        q = dst_dir / (p.stem + ".jpg")
        if not q.exists():
            with Image.open(p) as image:
                resized = image.convert("RGB").resize((size, size), Image.BICUBIC)
                resized.save(q, quality=95)
        out.append(str(q))
    return out


def list_images(folder):
    folder = Path(folder)
    if not folder.exists():
        return []
    return sorted(str(p) for p in folder.iterdir() if p.suffix.lower() in IMG_EXT)


# Dataset and image transforms
class ImgDS(Dataset):
    def __init__(self, items, tf):
        self.items = list(items)  # [(path, label_int)]
        self.tf = tf

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        p, y = self.items[i]
        with Image.open(p) as image:
            return self.tf(image.convert("RGB")), y


def make_tf(aug, size=224):
    if aug:
        return T.Compose(
            [
                T.RandomResizedCrop(size, scale=(0.6, 1.0), ratio=(0.8, 1.25)),
                T.RandomHorizontalFlip(),
                T.RandomVerticalFlip(),
                T.RandomRotation(30),
                T.ColorJitter(0.2, 0.2, 0.2, 0.02),
                T.ToTensor(),
                T.Normalize(MEAN, STD),
            ]
        )
    return T.Compose([T.Resize((size, size)), T.ToTensor(), T.Normalize(MEAN, STD)])


# Models and evaluation
def build_model(name, num_classes=len(CLASSES), pretrained=True):
    import timm

    return timm.create_model(name, pretrained=pretrained, num_classes=num_classes)


@torch.no_grad()
def predict(model, items, device, bs=64, workers=2):
    """Return (true_labels, probabilities) for a sequence of (path, label) pairs."""
    model.eval()
    dl = DataLoader(
        ImgDS(items, make_tf(False)),
        batch_size=bs,
        shuffle=False,
        num_workers=workers,
    )
    ys, ps = [], []
    for x, y in dl:
        with torch.autocast(device_type=device.type, enabled=device.type == "cuda"):
            logits = model(x.to(device))
        ps.append(torch.softmax(logits.float(), 1).cpu().numpy())
        ys.append(np.asarray(y))
    return np.concatenate(ys), np.concatenate(ps)


def metrics(y, p):
    yhat = p.argmax(1)
    return {
        "acc": float(accuracy_score(y, yhat)),
        "f1": float(
            f1_score(
                y,
                yhat,
                labels=sorted(set(y.tolist())),
                average="macro",
                zero_division=0,
            )
        ),
    }


def train_classifier(
    model_name,
    train_items,
    val_items,
    test_sets,
    aug,
    seed,
    steps=1500,
    bs=32,
    lr=1e-4,
    wd=0.05,
    warmup=100,
    eval_every=100,
    device=None,
    workers=2,
    pretrained=True,
    verbose=True,
):
    """Fine-tune for a fixed number of optimization steps across scenarios.

    Select the best model by macro-F1 on original validation images.
    test_sets maps evaluation names to (path, label) pairs; evaluate each
    supplied set once after restoring the best validation checkpoint.
    """
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    set_seed(seed)
    model = build_model(model_name, pretrained=pretrained).to(device)
    bs = min(bs, len(train_items))  # Handle training sets smaller than one batch.
    g = torch.Generator().manual_seed(seed)
    dl = DataLoader(
        ImgDS(train_items, make_tf(aug)),
        batch_size=bs,
        shuffle=True,
        drop_last=True,
        num_workers=workers,
        generator=g,
        persistent_workers=workers > 0,
    )
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)

    def lr_at(s):
        if s < warmup:
            return lr * (s + 1) / warmup
        return 0.5 * lr * (1 + math.cos(math.pi * (s - warmup) / max(1, steps - warmup)))

    scaler = torch.amp.GradScaler(enabled=device.type == "cuda")
    crit = nn.CrossEntropyLoss()
    best = {"f1": -1.0, "step": 0, "state": None}
    step, t0, it = 0, time.time(), iter(dl)
    while step < steps:
        try:
            x, y = next(it)
        except StopIteration:
            it = iter(dl)
            x, y = next(it)
        model.train()
        for gq in opt.param_groups:
            gq["lr"] = lr_at(step)
        with torch.autocast(device_type=device.type, enabled=device.type == "cuda"):
            loss = crit(model(x.to(device)), y.to(device))
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.step(opt)
        scaler.update()
        step += 1
        if step % eval_every == 0 or step == steps:
            yv, pv = predict(model, val_items, device, workers=workers)
            m = metrics(yv, pv)
            if m["f1"] > best["f1"]:
                best = {
                    "f1": m["f1"],
                    "step": step,
                    "state": copy.deepcopy(model.state_dict()),
                }
            if verbose:
                print(
                    f"  step {step:5d} loss {loss.item():.3f} "
                    f"val_f1 {m['f1']:.4f} (best {best['f1']:.4f})"
                )
    model.load_state_dict(best["state"])
    out = {
        "best_step": best["step"],
        "val_f1": best["f1"],
        "minutes": (time.time() - t0) / 60,
        "preds": {},
    }
    for name, items in test_sets.items():
        if len(items) == 0:
            continue
        yt, pt = predict(model, items, device, workers=workers)
        m = metrics(yt, pt)
        out[f"{name}_acc"], out[f"{name}_f1"] = m["acc"], m["f1"]
        out["preds"][name] = (yt, pt)
    return model, out


# Feature extraction
_FEAT_MODELS = {}


@torch.no_grad()
def extract_features(paths, device, name="vit_small_patch16_224.dino", bs=64, workers=2):
    """Extract L2-normalized features for memorization checks and t-SNE."""
    import timm

    if name not in _FEAT_MODELS:  # Load once per session.
        _FEAT_MODELS[name] = timm.create_model(name, pretrained=True, num_classes=0).eval()
    model = _FEAT_MODELS[name].to(device)
    dl = DataLoader(
        ImgDS([(p, 0) for p in paths], make_tf(False)),
        batch_size=bs,
        num_workers=workers,
    )
    feats = []
    for x, _ in dl:
        f = model(x.to(device)).float()
        feats.append(torch.nn.functional.normalize(f, dim=1).cpu())
    return torch.cat(feats).numpy()


# Splits and synthetic images
def load_split(root):
    root = Path(root)
    df = pd.read_csv(root / "data" / "split_seed42.csv")
    df["path"] = df.apply(
        lambda r: str(root / "data" / "proc512" / r["label"] / r["file"]),
        axis=1,
    )
    df["y"] = df["label"].map(C2I)
    return df


def real_train(df, tag="full"):
    d = df[df["split"] == "train"]
    if tag != "full":
        d = d[d[tag]]
    return d


def pick_synth(manifest, source, tag, label, n):
    """Select the first n retained images in filename order for nested ratios."""
    m = manifest[
        (manifest["source"] == source)
        & (manifest["tag"] == tag)
        & (manifest["label"] == label)
        & manifest["keep"]
    ]
    m = m.sort_values("file")
    if len(m) < n:
        print(f"  WARNING: {source}/{tag}/{label} has {len(m)} retained images; requested {n}")
    return m.head(n)
