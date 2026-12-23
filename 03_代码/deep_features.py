"""Frozen convolutional encoders. DeepCNN is the original six-layer model after adaptation."""
import hashlib
from pathlib import Path
import torch
from torch import nn
from torch.nn import functional as F
from torchvision import models,transforms
from PIL import Image,ImageOps
from data import CLASSES, build_transform
from predict import load_model
from adapt_deep import DATA,ROOT,OUT,EXTRA,read

DEVICE="cuda" if torch.cuda.is_available() else "cpu"
SEEDS=(42,43,44)


def datasets():
    public=read(DATA/"清单/public_v1_split.csv")
    return {
        **{s:[(DATA/"dataset-resized"/r["source_path"],r["name"]) for r in public if r["split"]==s]
           for s in ("train","val","test")},
        "extra":[(EXTRA/r["file"],r["label"]) for r in read(EXTRA/"train.csv")],
        "external":[(DATA/"图片"/r["新文件"],r["类别"]) for r in read(DATA/"编号与来源.csv")]
    }


class DeepFeatures(nn.Module):
    def __init__(self):
        super().__init__()
        self.nets=nn.ModuleList(load_model(OUT/f"deep_{s}/model.pt",DEVICE) for s in SEEDS)
        self.transform=build_transform(False)

    def forward(self,images):
        x=torch.stack([self.transform(im) for im in images]).to(DEVICE)
        z=F.interpolate(x[:,:,12:-12,12:-12],128,mode="bilinear",align_corners=False)
        views=torch.cat([x,x.flip(3),z,z.flip(3)])
        features,probs=[],[]
        for model in self.nets:
            v=views
            for block in model.stages:
                v=block(v)
            v=model.pool(v).flatten(1)
            features.append(F.normalize(v.reshape(4,len(images),256).mean(0)))
            probs.append(model.classifier(v).softmax(1).reshape(4,len(images),6).mean(0))
        return F.normalize(torch.cat(features,1)),torch.stack(probs).mean(0)


class AuxCNN(nn.Module):
    def __init__(self):
        super().__init__()
        model=models.convnext_base(weights=None)
        path=ROOT/".venv/convnext_base-6075fbad.pth"
        if path.exists():
            with path.open("rb") as f:
                assert hashlib.file_digest(f,"sha256").hexdigest()=="6075fbad31c688f9ed013922a59daf0fc2f4dc12e6e43bc01fa840c7bd1ca2cd"
        else:
            path=Path(torch.hub.get_dir())/"checkpoints"/path.name
        model.load_state_dict(torch.load(path,map_location="cpu",weights_only=True))
        model.classifier[2]=nn.Identity()
        self.model=model.to(DEVICE,memory_format=torch.channels_last)
        self.transform=transforms.Compose([transforms.ToTensor(),transforms.Normalize(
            (.485,.456,.406),(.229,.224,.225))])

    def forward(self,images):
        vec=[]
        for size in [224,320]:
            x=torch.stack([self.transform(im.resize((size,size),Image.Resampling.BICUBIC)) for im in images]).to(DEVICE)
            with torch.autocast("cuda",enabled=DEVICE=="cuda",dtype=torch.float16):
                f=self.model(torch.cat([x,x.flip(3)]))
            vec.append(F.normalize(f.float().reshape(2,len(images),-1).mean(0)))
        return F.normalize(sum(vec))


@torch.inference_mode()
def main():
    torch.set_num_threads(3)
    aux,deep=AuxCNN().eval(),DeepFeatures().eval()
    for split,rows in datasets().items():
        blocks=[]
        for i in range(0,len(rows),16):
            images=[]
            for p,label in rows[i:i+16]:
                with Image.open(p) as im:
                    images.append(ImageOps.exif_transpose(im).convert("RGB"))
            blocks.append([t.cpu() for t in (*deep(images),aux(images))])
        x,p,z=[torch.cat(v) for v in zip(*blocks)]
        assert torch.isfinite(z).all()
        y=torch.tensor([CLASSES.index(label) for _,label in rows])
        torch.save(dict(deep=x,probs=p,aux=z,y=y),OUT/f"{split}_cache.pt")
        print(split,len(rows),int((p.argmax(1)==y).sum()),flush=True)


if __name__=="__main__":
    main()
