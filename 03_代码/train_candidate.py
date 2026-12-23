"""Train a separate DeepCNN deployment candidate on public_v1 only."""
import csv
import hashlib
from pathlib import Path

import torch
import torch.nn.functional as F
from PIL import Image

from data import CLASSES, IMAGE_SIZE, IMAGE_MEAN, IMAGE_STD, build_transform
from models import build_model

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "02_数据"
OUT = ROOT / "04_实验" / "candidate"
EPOCHS, BATCH = 55, 64


def load_split(split):
    transform = build_transform(training=False)
    images, labels = [], []
    with (DATA / "清单/public_v1_split.csv").open(encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            if row["split"] != split:
                continue
            path = DATA / "dataset-resized" / row["source_path"]
            if hashlib.sha256(path.read_bytes()).hexdigest() != row["sha256"]:
                raise ValueError(path)
            with Image.open(path) as im:
                images.append(transform(im.convert("RGB")))
            labels.append(CLASSES.index(row["name"]))
    return torch.stack(images).cuda(), torch.tensor(labels, device="cuda")


def augment(x):
    # Independent horizontal flips, ±20 degree rotation, zoom and translation.
    a, scale, flip, dx, dy, contrast, light = torch.rand(7, len(x), device=x.device)
    a = (a - .5) * .70
    scale = .77 + .32 * scale
    s, c = a.sin() * scale, a.cos() * scale
    sign = (flip < .5).float() * 2 - 1
    theta = torch.stack([sign*c, -s, .2*dx-.1, sign*s, c, .2*dy-.1], 1)
    grid = F.affine_grid(theta.view(-1, 2, 3), x.shape, align_corners=False)
    x = F.grid_sample(x, grid, padding_mode="border", align_corners=False)
    return (x * (.8 + .4*contrast[:,None,None,None]) + .2*light[:,None,None,None] - .1).clamp(-1,1)


def main():
    torch.manual_seed(42)
    torch.set_num_threads(2)
    x, y = load_split("train")
    vx, vy = load_split("val")
    assert (len(x), len(vx)) == (1765, 378)
    train_one("deep", 42, OUT, x, y, vx, vy)


def train_one(key, seed, output, x, y, vx, vy, *, mask=None, weight=None):
    if mask is not None:
        from background_aug import randomize
    torch.manual_seed(seed)
    output.mkdir(exist_ok=False)
    model = build_model(key).cuda().to(memory_format=torch.channels_last)
    opt = torch.optim.AdamW(model.parameters(), weight_decay=.01)
    schedule = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=.003, epochs=EPOCHS, steps_per_epoch=(len(x)+BATCH-1)//BATCH, pct_start=.12)
    best = -1
    with (output/"history.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["epoch","train_loss","val_accuracy","val_correct"])
        for epoch in range(1, EPOCHS+1):
            model.train()
            total = torch.zeros((),device="cuda")
            for idx in torch.randperm(len(x), device="cuda").split(BATCH):
                opt.zero_grad(set_to_none=True)
                inputs = x[idx] if mask is None else randomize(x[idx], mask[idx])
                batch = augment(inputs).contiguous(memory_format=torch.channels_last)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    loss = F.cross_entropy(model(batch), y[idx], weight=weight, label_smoothing=.05)
                loss.backward()
                opt.step()
                schedule.step()
                total += loss.detach()*len(idx)
            model.eval()
            with torch.no_grad():
                pred = torch.cat([model(b) for b in vx.split(BATCH)]).argmax(1)
                correct = int((pred == vy).sum())
            writer.writerow([epoch,float(total)/len(x),correct/len(vy),correct])
            f.flush()
            if correct > best:
                best = correct
                torch.save(dict(model_type=key, state_dict=model.state_dict(),
                                classes=CLASSES, image_size=IMAGE_SIZE, num_channels=3,
                                mean=IMAGE_MEAN, std=IMAGE_STD, epoch=epoch,
                                val_accuracy=best/len(vy)), output/"model.pt")


if __name__ == "__main__":
    main()
