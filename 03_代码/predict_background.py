"""Four-view inference and equal-probability averaging, without any new training."""
import argparse
from pathlib import Path
import torch
from PIL import Image
from data import CLASSES, build_transform
from predict import load_model

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT/"04_实验"/"background55"


def ensemble(group, device, inputs):
    from torch.nn.functional import interpolate
    parent = OUTPUT.parent/"paired55" if group == "deep" else OUTPUT
    zoom = interpolate(inputs[:,:,12:-12,12:-12], (128,128), mode="bilinear", align_corners=False)
    total = 0
    for seed in (42,43,44):
        model = load_model(parent/f"{group}_{seed}"/"model.pt", device)
        for view in (inputs,inputs.flip(3),zoom,zoom.flip(3)):
            total = total + torch.cat([model(b) for b in view.split(64)]).softmax(1).cpu()
    return total/12


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("image", type=Path, nargs="?")
    parser.add_argument("--group", choices=["deep","bg","bg_weighted"], default="bg")
    parser.add_argument("--evaluate", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(4)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if not args.evaluate:
        if not args.image:
            parser.error("Provide an image or --evaluate")
        with Image.open(args.image) as im:
            x = build_transform(False)(im).unsqueeze(0).to(device)
        probs = ensemble(args.group,device,x)[0]
        for j in probs.argsort(descending=True):
            print(CLASSES[j],round(probs[j].item(),5))
        return
    from eval_background import external, metrics, load_split, save
    x,y,refs = external()
    tx,ty = load_split("test")
    rows = []
    details = [dict(file=r["新文件"],source=r["来源"],label=r["类别"]) for r in refs]
    for name,inputs,truth in (("mixed96",x,y),("public",tx,ty.cpu())):
        probs = {k: ensemble(k,device,inputs) for k in ("deep","bg","bg_weighted")}
        probs["all"] = sum(probs.values())/3
        for key,p in probs.items():
            assert torch.allclose(p.sum(1),torch.ones(len(p)),atol=1e-5)
            r = dict(split=name,group=key,**metrics(truth,p))
            rows.append(r)
            print(name,key,r["correct"],r["acc"],r["macro_f1"])
            if name == "mixed96":
                for row,j in zip(details,p.argmax(1).tolist()):
                    row[key] = CLASSES[j]
                print([sum(r[key]==r["label"] for r in details if r["source"]==s) for s in ("用户附件","TACO")])
    save(OUTPUT/"ensemble.csv",rows)
    save(OUTPUT/"ensemble96_predictions.csv",details)


if __name__ == "__main__":
    main()
