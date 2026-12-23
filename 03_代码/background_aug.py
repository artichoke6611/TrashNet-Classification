"""Train-only background randomization for 128px TrashNet images."""
import numpy as np
from scipy import ndimage as ndi
import torch
import torch.nn.functional as F


def foreground(rgb):
    # Fit a smooth illumination plane to the outer rim, ignoring outliers.
    h,w,_ = rgb.shape
    y,x = np.mgrid[-1:1:complex(h),-1:1:complex(w)]
    rim = (abs(x) > .93) | (abs(y) > .93)
    design = np.stack([x,y,np.ones_like(x)],-1)
    good = rim
    for _ in range(3):
        plane = design @ np.linalg.lstsq(design[good],rgb[good],rcond=None)[0]
        diff = abs(rgb-plane).max(2)
        good = rim & (diff <= np.quantile(diff[rim],.85))
    edge = np.maximum(np.abs(np.diff(rgb,axis=0,prepend=rgb[:1])).max(2),
                      np.abs(np.diff(rgb,axis=1,prepend=rgb[:,:1])).max(2))
    raw = (diff > np.clip(np.quantile(diff[rim],.80)*1.5,.10,.32)) | (edge > .085)
    mask = ndi.binary_closing(raw, iterations=3, border_value=0)
    mask = ndi.binary_fill_holes(mask)
    ids,n = ndi.label(mask)
    counts = np.bincount(ids.ravel())
    mask = (ids != 0) & (counts[ids] > 40)
    # Large cropped objects and heterogeneous borders are unreliable.
    if (not .035 < mask.mean() < .88 or np.quantile(diff[rim],.80) > .25
            or np.median(rgb[rim]) < .16 or mask[abs(x) > .85].mean() > .50):
        mask = np.ones_like(mask)  # Keep whole image if extraction is uncertain.
    return ndi.gaussian_filter(ndi.binary_dilation(mask,iterations=2).astype('f'),1.2)


def masks(x):
    # public_v1 has 4:3 landscape images with 16 px gray strips.
    assert torch.allclose(x[:,:,:16], torch.full_like(x[:,:,:16],1/255),atol=1e-6)
    a = x[:,:,16:112].permute(0,2,3,1).cpu().numpy()
    m = np.stack([foreground(im) for im in a])
    return F.pad(torch.from_numpy(m).to(x.device)[:,None], (0,0,16,16))


def randomize(x,mask):
    n = len(x)
    def rand(c=1):
        return torch.rand(n,c,1,1,device=x.device)
    def texture(size):
        noise = torch.randn(n,1,size,size,device=x.device)
        return F.interpolate(noise,128,mode='bilinear',align_corners=False)
    # Multi-scale texture, soft shadows, varied brightness and color.
    bg = (rand()-.5)*1.5 + (rand(3)-.5)*.45
    bg = bg + .20*texture(3) + rand()*.21*texture(18) + rand()*.16*texture(128)
    # Some backgrounds use shuffled training-image textures only.
    donor = x.roll(1,0)[:,:,16:112]
    patches = F.pixel_unshuffle(donor,8).flatten(2)
    idx = torch.rand(n,192,device=x.device).argsort(1)[:,None].expand(-1,patches.size(1),-1)
    shuffled = F.pixel_shuffle(patches.gather(2,idx).view(n,192,12,16),8)
    shuffled = F.interpolate(shuffled,128,mode="bilinear",align_corners=False)
    bg = torch.where(rand()<.4, bg*.65+shuffled*.55,bg)
    mix = (rand()<.70).float()*(1-mask)*.9
    x = x*(1-mix)+bg.clamp(-1,1)*mix
    x = x + (rand(3)-.5)*.13
    gray = x.mean(1,keepdim=True)
    x = gray + (x-gray)*(.5+rand())
    return x.clamp(-1,1)
