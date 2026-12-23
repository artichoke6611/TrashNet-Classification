"""Evaluate the frozen deployment checkpoint separately from the original three runs."""
import csv
import hashlib
import json

import torch
from predict import load_model
from train_candidate import CLASSES, DATA, OUT, load_split


def main():
    path = OUT / "model.pt"
    model = load_model(path, "cuda")
    images, truth = load_split("test")
    assert len(images) == 378
    with torch.inference_mode():
        probs = torch.cat([model(b) for b in images.split(64)]).softmax(1)
    pred = probs.argmax(1)
    cm = torch.bincount(truth*6 + pred, minlength=36).reshape(6, 6)
    f1 = 2 * cm.diag() / (cm.sum(0) + cm.sum(1)).clamp_min(1)
    metrics = dict(split="public_v1/test", classes=CLASSES, total=len(images),
                   correct=int(cm.trace()), accuracy=int(cm.trace())/len(images),
                   macro_f1=f1.mean().item(), confusion_matrix=cm.tolist(),
                   checkpoint_sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    print(metrics)
    (OUT/"metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    with (DATA/"清单/public_v1_split.csv").open(encoding="utf-8-sig") as f:
        paths = [r["path"] for r in csv.DictReader(f) if r["split"] == "test"]
    with (OUT/"predictions.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["path", "truth", "prediction", *CLASSES])
        for p, y, guess, scores in zip(paths, truth.tolist(), pred.tolist(), probs.tolist()):
            writer.writerow([p, CLASSES[y], CLASSES[guess], *scores])


if __name__ == "__main__":
    main()
