"""Continue training the existing six-convolution DeepCNN. No pretrained teacher."""
from train_candidate import DATA, ROOT, load_split, augment, build_transform, CLASSES
from predict import load_model
from PIL import Image
import torch
import torch.nn.functional as F
import csv

OUT=ROOT/"04_实验"/"cnn_extend"
EXTRA=DATA/"taco_train_only"

def read(p):
    with p.open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def main():
    torch.set_num_threads(2)
    OUT.mkdir(exist_ok=True)
    x,y=load_split("train")
    vx,vy=load_split("val")
    rows=read(EXTRA/"train.csv")
    excluded={int(r["文件"].split("_")[-1].split(".")[0]) for r in read(DATA/"编号与来源.csv") if r["来源"]=="TACO"}
    assert all(int(r["source_id"]) not in excluded for r in rows)
    aug=build_transform(False)
    ex=torch.stack([aug(Image.open(EXTRA/r["file"])) for r in rows]).cuda()
    ey=torch.tensor([CLASSES.index(r["label"]) for r in rows],device="cuda")
    weights=ey.bincount().float().rsqrt()[ey]
    for seed in [42,43,44]:
        out=OUT/f"deep_{seed}"
        out.mkdir(exist_ok=True)
        torch.manual_seed(seed)
        path=ROOT/f"04_实验/paired55/deep_{seed}/model.pt"
        state=torch.load(path,map_location="cpu",weights_only=True)
        model=load_model(path,"cuda").to(memory_format=torch.channels_last)
        opt=torch.optim.AdamW(model.parameters(),lr=.00025)
        scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(opt,20)
        best=-1
        with (out/"adapt.csv").open("w",newline="") as f:
            log=csv.writer(f)
            log.writerow(["epoch","public_val_correct"])
            for epoch in range(1,21):
                model.train()
                for ii in torch.randperm(len(y),device="cuda").split(48):
                    jj=torch.multinomial(weights,24,replacement=True)
                    a,b=augment(x[ii]),augment(ex[jj])
                    z=torch.cat([a,b]).contiguous(memory_format=torch.channels_last)
                    opt.zero_grad(set_to_none=True)
                    with torch.autocast("cuda",dtype=torch.bfloat16):
                        loss=F.cross_entropy(model(z),torch.cat([y[ii],ey[jj]]),label_smoothing=.04)
                    loss.backward()
                    opt.step()
                scheduler.step()
                model.eval()
                with torch.no_grad():
                    pred=torch.cat([model(t) for t in vx.split(64)]).argmax(1)
                    n=int((pred==vy).sum())
                log.writerow([epoch,n])
                if n>best:
                    best=n
                    state.update(state_dict=model.state_dict(),adapt_epoch=epoch,val_accuracy=n/len(vy))
                    torch.save(state,out/"model.pt")
        print(seed,best,flush=True)


if __name__=="__main__":
    main()
