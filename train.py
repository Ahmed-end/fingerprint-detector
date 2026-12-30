"""Train the detector and evaluate it on people never seen in training.

    python train.py --data path/to/SOCOFing
"""
import argparse
import random
from pathlib import Path

import torch
import torch.nn as nn
from PIL import Image
from sklearn.metrics import classification_report, confusion_matrix
from torch.utils.data import DataLoader, Dataset

from common import CLASSES, build_model, preprocess

SUFFIX = {"Obl": 1, "CR": 2, "Zcut": 3}


def resolve_device(requested):
    if requested == "cpu":
        return torch.device("cpu")
    if requested == "cuda" and not torch.cuda.is_available():
        raise SystemExit("CUDA was requested with --device cuda, but CUDA is not available.")

    if torch.cuda.is_available():
        try:
            gpu = torch.cuda.get_device_name(0)
            sample = torch.randn(1, 3, 8, 8, device="cuda")
            torch.nn.functional.conv2d(sample, torch.randn(64, 3, 3, 3, device="cuda"))
            torch.cuda.synchronize()
            return torch.device("cuda")
        except RuntimeError as exc:
            if requested == "cuda":
                raise SystemExit(f"CUDA was requested but cannot execute operations on {gpu}: {exc}")
            print(f"warning: CUDA is unavailable for this GPU ({gpu}); falling back to CPU.")

    return torch.device("cpu")


def scan(root: Path):
    """Return (path, label, person_id, level). Filenames look like 1__M_Left_index_finger_CR.BMP"""
    items = {}
    for path in sorted(root.rglob("*")):
        if path.suffix.lower() != ".bmp":
            continue
        last = path.stem.split("_")[-1]
        label = SUFFIX.get(last, 0)
        level = path.parent.name.replace("Altered-", "") if label else "Real"
        person = int(path.name.split("__")[0])
        # keyed this way so a duplicated copy of the dataset is counted once
        items[(level, path.name)] = (path, label, person, level)
    if not items:
        raise SystemExit(f"No .BMP files found under {root}")
    return list(items.values())


class Prints(Dataset):
    def __init__(self, items):
        self.items = items

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        path, label, _, _ = self.items[i]
        return preprocess(Image.open(path)), label


@torch.no_grad()
def predict(model, loader, device):
    model.eval()
    preds, labels = [], []
    for x, y in loader:
        preds += model(x.to(device)).argmax(1).cpu().tolist()
        labels += y.tolist()
    return labels, preds


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--epochs", type=int, default=5)
    p.add_argument("--batch", type=int, default=64)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    a = p.parse_args()
    torch.manual_seed(0)
    device = resolve_device(a.device)

    items = scan(a.data)
    people = sorted({it[2] for it in items})
    random.Random(0).shuffle(people)
    n = len(people)
    groups = {
        "train": set(people[: int(0.7 * n)]),
        "val": set(people[int(0.7 * n) : int(0.85 * n)]),
        "test": set(people[int(0.85 * n) :]),
    }
    split = {k: [it for it in items if it[2] in ids] for k, ids in groups.items()}
    counts = [sum(it[1] == c for it in split["train"]) for c in range(len(CLASSES))]
    print(f"device: {device} | people: {n} | train images per class: {dict(zip(CLASSES, counts))}")
    if min(counts) == 0:
        raise SystemExit("A class is missing: --data must contain both Real and Altered folders.")

    def loader(part, shuffle=False):
        return DataLoader(Prints(part), batch_size=a.batch, shuffle=shuffle, num_workers=a.workers)

    model = build_model(pretrained=True).to(device)
    weights = torch.tensor([sum(counts) / (len(CLASSES) * c) for c in counts], device=device)
    loss_fn = nn.CrossEntropyLoss(weight=weights)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-2)
    train_dl, val_dl = loader(split["train"], True), loader(split["val"])

    best = -1.0
    for epoch in range(a.epochs):
        model.train()
        for x, y in train_dl:
            loss = loss_fn(model(x.to(device)), y.to(device))
            opt.zero_grad()
            loss.backward()
            opt.step()
        y_true, y_pred = predict(model, val_dl, device)
        f1 = classification_report(y_true, y_pred, output_dict=True, zero_division=0)["macro avg"]["f1-score"]
        print(f"epoch {epoch + 1}: val macro F1 {f1:.4f}")
        if f1 > best:
            best = f1
            torch.save(model.state_dict(), "model.pt")

    model.load_state_dict(torch.load("model.pt", map_location=device))
    y_true, y_pred = predict(model, loader(split["test"]), device)
    lines = [
        classification_report(y_true, y_pred, target_names=CLASSES, digits=4, zero_division=0),
        "Confusion matrix (rows = truth, columns = prediction):",
        str(confusion_matrix(y_true, y_pred)),
        "",
        "Accuracy by difficulty level:",
    ]
    for level in sorted({it[3] for it in split["test"]}):
        hits = [t == pr for t, pr, it in zip(y_true, y_pred, split["test"]) if it[3] == level]
        lines.append(f"  {level}: {sum(hits) / len(hits):.4f} ({len(hits)} images)")
    report = "\n".join(lines)
    print(report)
    Path("results.txt").write_text(report)


if __name__ == "__main__":
    main()
