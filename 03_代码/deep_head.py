"""Matched ablations with one six-class head. No test labels in fitting."""
from deep_features import *
import csv
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score,confusion_matrix


def cache(s):
    return torch.load(OUT/f"{s}_cache.pt",weights_only=True,map_location="cpu")


def fit(x,y,weights):
    lr=LogisticRegression(C=12.,max_iter=500).fit(x,y,sample_weight=weights)
    return dict(w=torch.tensor(lr.coef_.T,dtype=torch.float32),
                b=torch.tensor(lr.intercept_,dtype=torch.float32))


def main():
    torch.set_num_threads(2)
    a,b=cache("train"),cache("extra")
    # Equal total weight for each domain, balanced within each domain.
    weights=torch.cat([len(a["y"])/(6*t["y"].bincount()[t["y"]].float()) for t in (a,b)])
    y=torch.cat([a["y"],b["y"]])
    deep,aux=[torch.cat([a[k],b[k]]) for k in ("deep","aux")]
    heads={k:fit(x,y,weights) for k,x in [
        ("deep",deep),("aux",aux),("joint",torch.cat([deep,aux],1))]}
    torch.save(heads["joint"],OUT/"joint.pt")
    rows=[]
    for name in ("val","test","external"):
        data=cache(name)
        y=data["y"]
        scores={"adapt":data["probs"]}
        for k,h in heads.items():
            x=torch.cat([data["deep"],data["aux"]],1) if k=="joint" else data[k]
            scores[k]=(x@h["w"]+h["b"]).softmax(1)
        for k,p in scores.items():
            pred=p.argmax(1)
            n=int((pred==y).sum())
            macro=f1_score(y,pred,average="macro")
            rows.append([name,k,n,len(y),n/len(y),macro])
            print(name,k,n,round(n/len(y),4),round(macro,4))
            if name=="external":
                print(confusion_matrix(y,pred).tolist())
        print("changed",int((scores["joint"].argmax(1)!=scores["aux"].argmax(1)).sum()))
        with (OUT/f"{name}_predictions.csv").open("w",encoding="utf-8-sig",newline="") as f:
            w=csv.writer(f)
            w.writerow(["file","label",*scores])
            for i,(path,label) in enumerate(datasets()[name]):
                assert label==CLASSES[y[i]]
                w.writerow([path.name,label,*[CLASSES[p[i].argmax()] for p in scores.values()]])
    with (OUT/"summary.csv").open("w",encoding="utf-8-sig",newline="") as f:
        w=csv.writer(f)
        w.writerow(["split","model","correct","n","accuracy","macro_f1"])
        w.writerows(rows)


if __name__=="__main__":
    main()
