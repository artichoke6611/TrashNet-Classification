from predict_deep_plus import DeepCNNPlus
from deep_features import *
import collections


@torch.inference_mode()
def main():
    torch.set_num_threads(3)
    model=DeepCNNPlus()
    assert not any(isinstance(m,nn.MultiheadAttention) for m in model.modules())
    sources=read(DATA/"编号与来源.csv")
    for split in ["test","external"]:
        paths=datasets()[split]
        labels=read(OUT/f"{split}_predictions.csv")
        predicted=[]
        for start in range(0,len(paths),16):
            ims=[]
            for p,_ in paths[start:start+16]:
                with Image.open(p) as im:
                    ims.append(ImageOps.exif_transpose(im).convert("RGB"))
            predicted.extend(model(ims).argmax(1).tolist())
        correct=collections.Counter()
        total=collections.Counter()
        for j,i in enumerate(predicted):
            assert CLASSES[i]==labels[j]["joint"]
            key=sources[j]["来源"] if split=="external" else split
            total[key]+=1
            correct[key]+=int(CLASSES[i]==paths[j][1])
        print(split,correct,total)
        assert sum(correct.values())>=(322 if split=="test" else 58)


if __name__=="__main__":
    main()
