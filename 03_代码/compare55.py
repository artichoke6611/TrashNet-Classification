"""Paired 55-epoch experiments. Select by mean validation accuracy only."""
import csv
import json
import statistics
import torch
from predict import load_model
from train_candidate import ROOT, BATCH, EPOCHS, load_split, train_one

OUT = ROOT / "04_实验" / "paired55"
MODELS = ("base", "deep", "wide")
SEEDS = (42, 43, 44)


def score(path, x, y):
    model = load_model(path, "cuda")
    with torch.inference_mode():
        pred = torch.cat([model(b) for b in x.split(BATCH)]).argmax(1)
    cm = torch.bincount(y * 6 + pred, minlength=36).reshape(6, 6)
    f1 = 2 * cm.diag().double() / (cm.sum(0) + cm.sum(1)).clamp_min(1)
    return int(cm.trace()) / len(y), f1.mean().item(), cm.tolist()


def save(name, rows):
    with (OUT / name).open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def main():
    torch.set_num_threads(2)
    OUT.mkdir(exist_ok=False)
    train, val = load_split("train"), load_split("val")
    assert (len(train[1]), len(val[1])) == (1765, 378)
    rows = []
    for seed in SEEDS:
        for key in MODELS:
            folder = OUT / f"{key}_{seed}"
            train_one(key, seed, folder, *train, *val)
            history = list(csv.DictReader((folder/"history.csv").open()))
            assert len(history) == EPOCHS
            best = max(history, key=lambda r: int(r["val_correct"]))
            rows.append(dict(model=key, seed=seed, epochs=EPOCHS, best_epoch=int(best["epoch"]),
                             val_accuracy=float(best["val_accuracy"])))
            print(rows[-1], flush=True)
            save("validation.csv", rows)
    means = {k: statistics.mean(r["val_accuracy"] for r in rows if r["model"] == k)
             for k in MODELS}
    winner = max(MODELS, key=means.get)
    (OUT/"selection.json").write_text(json.dumps(dict(val_means=means, model=winner,
        seeds=SEEDS, epochs=EPOCHS, torch=torch.__version__), indent=2), encoding="utf-8")
    test = load_split("test")
    assert len(test[1]) == 378
    for row in rows:
        folder = OUT / f"{row['model']}_{row['seed']}"
        acc, f1, cm = score(folder/"model.pt", *test)
        row.update(test_accuracy=acc, macro_f1=f1)
        (folder/"metrics.json").write_text(json.dumps(dict(**row, confusion_matrix=cm), indent=2))
    save("runs.csv", rows)
    summary = []
    for k in MODELS:
        r = dict(model=k)
        for metric in ("val_accuracy","test_accuracy","macro_f1"):
            values = [v[metric] for v in rows if v["model"] == k]
            r[metric+"_mean"] = statistics.mean(values)
            r[metric+"_sd"] = statistics.stdev(values)
        summary.append(r)
    save("summary.csv", summary)
    print(summary)


if __name__ == "__main__":
    main()
