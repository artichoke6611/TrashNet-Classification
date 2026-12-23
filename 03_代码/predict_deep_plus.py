"""Pure CNN predictor. Pass PIL images, never metadata or provenance."""
import argparse
import json
from deep_features import DeepFeatures,AuxCNN,DEVICE,OUT,CLASSES,Image,ImageOps,torch,nn


class DeepCNNPlus(nn.Module):
    """Replace the six-layer DeepCNN classification head with a joint linear head."""
    def __init__(self):
        super().__init__()
        self.deep=DeepFeatures()
        self.aux=AuxCNN()
        state=torch.load(OUT/"joint.pt",map_location="cpu",weights_only=True)
        self.classifier=nn.Linear(3*256+1024,6)
        self.classifier.load_state_dict({"weight":state["w"].T,"bias":state["b"]})
        self.to(DEVICE).eval()

    def forward(self,images):
        deep,_=self.deep(images)
        aux=self.aux(images)
        return self.classifier(torch.cat([deep,aux],dim=1))


@torch.inference_mode()
def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("image")
    args=parser.parse_args()
    torch.set_num_threads(4)
    model=DeepCNNPlus()
    with Image.open(args.image) as im:
        scores=model([ImageOps.exif_transpose(im).convert("RGB")]).softmax(1)[0].tolist()
    print(json.dumps(dict(zip(CLASSES,scores)),indent=2))


if __name__=="__main__":
    main()
