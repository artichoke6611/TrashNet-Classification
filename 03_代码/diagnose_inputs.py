"""Post-hoc input diagnostics only. No training or checkpoint selection."""
import csv
import statistics
from collections import Counter
from PIL import Image
import torch
import torch.nn.functional as F
from train_candidate import DATA, CLASSES, build_transform
from compare55 import OUT, SEEDS
from predict import load_model


def read(path):
    with path.open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def measure(group, paths, models):
    x, y, sizes = [], [], Counter()
    transform = build_transform(False)
    for path, label in paths:
        with Image.open(path) as im:
            sizes["landscape" if im.width > im.height else
                  "portrait" if im.height > im.width else "square"] += 1
            x.append(transform(im))
            y.append(CLASSES.index(label))
    x, y = torch.stack(x).cuda(), torch.tensor(y).cuda()
    print(group, sizes)
    # Replace identical top/bottom strips in all inputs. Interior unchanged.
    mid = x[:, :, 16:112]
    variants = {"original": x,
                "gray_edges": F.pad(mid, (0, 0, 16, 16), value=1/255),
                "reflected_edges": F.pad(mid, (0, 0, 16, 16), mode="reflect"),
                "gray_frame": F.pad(F.interpolate(x, (96,128), mode="bilinear",
                                      align_corners=False), (0,0,16,16), value=1/255)}
    for variant, batch in variants.items():
        hits, papers = [], []
        for model in models:
            pred = torch.cat([model(b) for b in batch.split(32)]).argmax(1)
            hits.append(int((pred == y).sum()))
            papers.append(int((pred == CLASSES.index("paper")).sum()))
        print(variant, hits, papers)
        yield [group, variant, len(y), *hits, *papers, statistics.mean(hits)/len(y)]


@torch.inference_mode()
def main():
    torch.set_num_threads(2)
    public = [(DATA/"dataset-resized"/r["source_path"],r["name"]) for r in
              read(DATA/"清单/public_v1_split.csv") if r["split"] == "test"]
    ext = read(DATA/"编号与来源.csv")
    models = [load_model(OUT/f"deep_{s}"/"model.pt", "cuda") for s in SEEDS]
    with (OUT/"input_diagnostics.csv").open("w",encoding="utf-8-sig",newline="") as f:
        w = csv.writer(f)
        w.writerow(["group","input","n",*[f"correct_{s}" for s in SEEDS],
                    *[f"paper_predictions_{s}" for s in SEEDS],"mean_acc"])
        w.writerows(measure("public_test", public, models))
        for source in ("用户附件", "TACO"):
            paths = [(DATA/"图片"/r["新文件"],r["类别"]) for r in ext if r["来源"] == source]
            w.writerows(measure(source,paths,models))


if __name__ == "__main__":
    main()
