"""Optional additional training samples from TACO, https://github.com/pedropro/TACO."""
from pathlib import Path
import csv, json, urllib.request, io, hashlib
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from PIL import Image,ImageOps
from scipy.fft import dctn

DATA=Path(__file__).resolve().parents[1]/"02_数据"
OUT=DATA/"taco_train_only"
GROUPS={"cardboard":[13,14,15,17,18,19], "glass":[6,23,26],
        "metal":[10,11,12], "paper":[30,31,32,33,34], "plastic":[4,5,21,24,40],
        "trash":[22,25,42,46,54,57]}
def ph(im):
    v=dctn(np.array(im.convert('L').resize((32,32)),dtype=float))[:8,:8]
    return int.from_bytes(np.packbits(v>np.median(v)).tobytes(),"big")

def main():
    OUT.mkdir(exist_ok=True)
    d=json.loads((DATA/"taco.json").read_bytes())
    refs=list(csv.DictReader((DATA/"编号与来源.csv").open(encoding="utf-8-sig")))
    excluded={int(r["文件"].split("_")[-1].split(".")[0]) for r in refs if r["来源"]=="TACO"}
    urls={r["来源链接"] for r in refs}
    assert len(excluded)==88
    protected=[ph(Image.open(DATA/"图片"/r["新文件"])) for r in refs]
    for r in csv.DictReader((DATA/"清单/public_v1_split.csv").open(encoding="utf-8-sig")):
        if r["split"]!="train":protected.append(ph(Image.open(DATA/"dataset-resized"/r["source_path"])))
    images={i["id"]:i for i in d["images"]}
    cats={v:k for k,vs in GROUPS.items() for v in vs}
    jobs={}
    for a in sorted(d["annotations"],key=lambda a:-a["area"]):
        j,k=a["image_id"],a["category_id"]
        im=images[j]
        if j in excluded or im["flickr_url"] in urls or not im["flickr_640_url"] or k not in cats:continue
        if a["area"]/(im["width"]*im["height"]) < .001:continue
        jobs.setdefault(j,[]).append(a)
    def fetch(j):
        meta=images[j]
        local=OUT/f"source_{j}.jpg"
        url=meta["flickr_640_url"]
        try:
            if not local.exists():
                prev=DATA/f"TACO备选/new_{j}.jpg"
                if prev.exists():b=prev.read_bytes()
                else:
                    req=urllib.request.Request(url,headers={"User-Agent":"TrashNetCourse/1.0 (educational image selection)"})
                    b=urllib.request.urlopen(req,timeout=15).read()
                Image.open(io.BytesIO(b)).load()
                local.write_bytes(b)
            with Image.open(local) as src:
                im=ImageOps.exif_transpose(src).convert("RGB")
            if abs((im.width/im.height)/(meta["width"]/meta["height"])-1)>.03:return []
            rows=[]
            for a in jobs[j][:3]:
                x,y,w,h=a["bbox"]
                u,v=im.width/meta["width"],im.height/meta["height"]
                if max(w*u,h*v)<45:continue
                for side in (1.46,):
                    r=side*max(w,h)/2
                    cx,cy=x+w/2,y+h/2
                    box=(max(0,cx-r)*u,max(0,cy-r)*v,min(meta["width"],cx+r)*u,min(meta["height"],cy+r)*v)
                    crop=im.crop(box)
                    if min(crop.size)<40:continue
                    path=OUT/f"item_{j}_{a['id']}.jpg"
                    crop.save(path,quality=94)
                    rows.append((path.name,cats[a["category_id"]],j,a["category_id"],url,ph(crop)))
            return rows
        except Exception as ex:
            print(j,str(ex)[:70])
            return []
    kept=[]
    with ThreadPoolExecutor(6) as pool:
        for rows in pool.map(fetch,sorted(jobs)):
            for *row,h in rows:
                if min((h^p).bit_count() for p in protected)<=10:continue
                protected.append(h)
                kept.append(row)
    with (OUT/"train.csv").open("w",encoding="utf-8-sig",newline="") as f:
        w=csv.writer(f)
        w.writerow(["file","label","source_id","category_id","url"])
        w.writerows(kept)
    print(len(jobs),len(kept),Counter(r[1] for r in kept))
if __name__=="__main__":
    main()
