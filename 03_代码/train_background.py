"""Background ablation. All model selection uses public_v1 validation."""
import torch
from background_aug import masks, randomize
from train_candidate import ROOT, load_split, train_one
from torchvision.utils import save_image

OUT = ROOT/"04_实验"/"background55"


def main():
    torch.set_num_threads(2)
    x,y = load_split("train")
    vx,vy = load_split("val")
    assert (len(y),len(vy)) == (1765,378)
    OUT.mkdir(exist_ok=True)
    m = masks(x)
    torch.manual_seed(42)
    idx = torch.cat([(y==k).nonzero().flatten()[:4] for k in range(6)])
    samples = torch.stack([x[idx], randomize(x[idx],m[idx])],1).flatten(0,1)
    save_image((samples+1)/2, OUT/"augmentation.jpg", nrow=8)
    weights = len(y)/(6*y.bincount().float())
    for seed in [42,43,44]:
        for key,weight in [("bg",None),("bg_weighted",weights)]:
            path = OUT/f"{key}_{seed}"
            if (path/"complete").is_file():
                continue
            train_one("deep",seed,path,x,y,vx,vy,mask=m,weight=weight)
            (path/"complete").touch()
            print(path,flush=True)


if __name__ == "__main__":
    main()
