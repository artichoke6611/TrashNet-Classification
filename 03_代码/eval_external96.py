"""Evaluate the separate mixed-source images only after validation selection."""
import csv
import hashlib
import json
from pathlib import Path
import statistics

import torch
from PIL import Image
from compare55 import MODELS, OUT, SEEDS, save
from train_candidate import DATA, CLASSES, build_transform
from predict import load_model


def fingerprint(path):
    with Image.open(path) as im:
        return im.size, hashlib.sha256(im.convert("RGB").tobytes()).digest()


def main():
    selection = json.loads((OUT/"selection.json").read_text())
    print("Selected on validation:", selection["model"])
    transform = build_transform(training=False)
    with (DATA/"编号与来源.csv").open(encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    images, labels, hashes = [], [], set()
    for row in rows:
        path = DATA/"图片"/row["新文件"]
        if hashlib.sha256(path.read_bytes()).hexdigest() != row["sha256"]:
            raise ValueError(path)
        hashes.add(fingerprint(path))
        with Image.open(path) as im:
            images.append(transform(im))
        labels.append(CLASSES.index(row["类别"]))
    assert len(rows) == len(hashes) == 96
    with (DATA/"清单/public_v1_split.csv").open(encoding="utf-8-sig") as f:
        public = list(csv.DictReader(f))
    assert len(public) == 2521
    assert not hashes.intersection(fingerprint(DATA/"dataset-resized"/r["source_path"]) for r in public)
    print("96 unique, no exact RGB overlaps with public_v1")
    x = torch.stack(images).cuda()
    y = torch.tensor(labels)
    results = []
    predictions = [dict(file=r["新文件"], source=r["来源"], label=r["类别"]) for r in rows]
    for key in MODELS:
        scores = []
        for seed in SEEDS:
            name = f"{key}_{seed}"
            model = load_model(OUT/name/"model.pt", "cuda")
            with torch.inference_mode():
                pred = torch.cat([model(b) for b in x.split(32)]).argmax(1).cpu()
            cm = torch.bincount(y*6 + pred, minlength=36).view(6,6)
            f1 = (2 * cm.diag().double() / (cm.sum(0) + cm.sum(1)).clamp_min(1)).mean().item()
            correct = int(cm.trace())
            scores.append((correct/96, f1))
            for r, j in zip(predictions, pred.tolist()):
                r[name] = CLASSES[j]
        results.append(dict(model=key, correct_counts=str([round(a*96) for a,b in scores]),
            accuracy_mean=statistics.mean(a for a,b in scores), accuracy_sd=statistics.stdev(a for a,b in scores),
            macro_f1_mean=statistics.mean(b for a,b in scores), macro_f1_sd=statistics.stdev(b for a,b in scores)))
    save("external96.csv", results)
    save("external96_predictions.csv", predictions)
    print(results)


if __name__ == "__main__":
    main()
