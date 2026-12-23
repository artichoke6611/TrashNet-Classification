"""Evaluate paired DeepCNNs, with an optional fixed center zoom + flip ensemble."""
import csv
import hashlib
import json
import statistics
import torch
import torch.nn.functional as F
from PIL import Image
from predict import load_model
from train_candidate import ROOT, DATA, CLASSES, load_split, build_transform
from train_background import OUT

SEEDS = (42,43,44)


def read(p):
    with p.open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def save(p, rows):
    with p.open("w",encoding="utf-8-sig",newline="") as f:
        writer = csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def external():
    rows = read(DATA/"编号与来源.csv")
    assert len(rows)==96
    transform = build_transform(False)
    x,y = [],[]
    for row in rows:
        path = DATA/"图片"/row["新文件"]
        if hashlib.sha256(path.read_bytes()).hexdigest()!=row["sha256"]:
            raise ValueError(path)
        with Image.open(path) as im:
            x.append(transform(im))
        y.append(CLASSES.index(row["类别"]))
    return torch.stack(x).cuda(), torch.tensor(y), rows


def scores(model,x):
    def run(images):
        return torch.cat([model(b) for b in images.split(64)]).softmax(1).cpu()
    p = run(x)
    z = F.interpolate(x[:,:,12:-12,12:-12],128,mode="bilinear",align_corners=False)
    return {"single": p, "views4": (p+run(x.flip(3))+run(z)+run(z.flip(3)))/4}


def metrics(y,prob):
    pred = prob.argmax(1)
    cm = torch.bincount(y*6+pred,minlength=36).reshape(6,6)
    actual, guessed = cm.sum(1), cm.sum(0)
    f1 = 2*cm.diag().double()/(actual+guessed).clamp_min(1)
    result = dict(correct=int(cm.trace()), acc=float(cm.trace())/len(y), macro_f1=float(f1.mean()))
    for j,c in enumerate(CLASSES):
        result[c+"_recall"] = int(cm[j,j])/max(1,int(actual[j]))
        result[c+"_precision"] = int(cm[j,j])/max(1,int(guessed[j]))
        result[c+"_pred"] = int(guessed[j])
    return result


@torch.inference_mode()
def main():
    torch.set_num_threads(2)
    x,y,refs = external()
    tx,ty = load_split("test")
    records,summary = [],[]
    images = [dict(file=r["新文件"], source=r["来源"], truth=r["类别"]) for r in refs]
    for group in ("deep","bg","bg_weighted"):
        parent = ROOT/"04_实验"/"paired55" if group=="deep" else OUT
        for seed in SEEDS:
            folder = parent/f"{group}_{seed}"
            history = read(folder/"history.csv")
            assert len(history)==55
            best = max(history,key=lambda r:int(r["val_correct"]))
            model = load_model(folder/"model.pt","cuda")
            for split,inputs,truth in (("public",tx,ty.cpu()),("mixed96",x,y)):
                for mode,p in scores(model,inputs).items():
                    if split=="mixed96":
                        for r,j in zip(images,p.argmax(1).tolist()):
                            r[f"{group}_{seed}_{mode}"] = CLASSES[j]
                    records.append(dict(group=group,seed=seed,split=split,mode=mode,
                                        best_epoch=best["epoch"],val=float(best["val_accuracy"]),
                                        **metrics(truth,p)))
        for split in ("public","mixed96"):
            for mode in ("single","views4"):
                part = [r for r in records if (r["group"],r["split"],r["mode"])==(group,split,mode)]
                row = dict(group=group,split=split,mode=mode)
                for k in list(part[0])[5:]:
                    vals = [r[k] for r in part]
                    row[k] = statistics.mean(vals)
                    if k in ("acc","macro_f1"):
                        row[k+"_sd"] = statistics.stdev(vals)
                summary.append(row)
                print(group,split,mode,[r["correct"] for r in part],
                      [round(row[k],4) for k in ("acc","acc_sd","macro_f1","trash_recall","trash_precision","paper_recall","paper_pred")])
    save(OUT/"runs.csv",records)
    save(OUT/"summary.csv",summary)
    save(OUT/"predictions96.csv",images)


if __name__=="__main__":
    main()
