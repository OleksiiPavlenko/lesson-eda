#!/usr/bin/env python3
# -*- coding: utf-8 -*-
from pathlib import Path
import numpy as np
from PIL import Image
import torch
from torchvision.models import resnet18, ResNet18_Weights
BASE = Path(__file__).resolve().parents[1]
DATA = BASE/'data'/'real_dogs'; REPORTS = BASE/'reports'; REPORTS.mkdir(parents=True, exist_ok=True)
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
weights = ResNet18_Weights.DEFAULT
model = resnet18(weights=weights).to(device).eval()
preprocess = weights.transforms()
def gradcam(img, target_layer='layer4'):
    feats={}
    def fwd(m,i,o): feats['act']=o.detach()
    def bwd(m,gi,go): feats['grad']=go[0].detach()
    layer = dict(model.named_modules())[target_layer]
    h1=layer.register_forward_hook(fwd); h2=layer.register_backward_hook(bwd)
    x=preprocess(img).unsqueeze(0).to(device); out=model(x); cls=out.argmax(1); loss=out[0,cls]
    model.zero_grad(); loss.backward()
    act=feats['act'][0]; grad=feats['grad'][0]; w=grad.mean(dim=(1,2),keepdim=True)
    cam=(w*act).sum(0).cpu().numpy(); cam=np.maximum(cam,0); cam/=cam.max()+1e-8
    h1.remove(); h2.remove()
    return Image.fromarray((cam*255).astype(np.uint8)).resize(img.size)
def overlay(img, cam, alpha=0.45):
    import matplotlib.cm as cm
    heat = Image.fromarray(np.uint8(cm.jet(np.array(cam)/255.0)*255)).convert('RGBA')
    return Image.blend(img.convert('RGBA'), heat, alpha)
if __name__=='__main__':
    ps = sorted([p for p in DATA.iterdir() if p.suffix.lower() in ('.jpg','.jpeg','.png')])
    if not ps: print('Put images to data/real_dogs'); exit()
    im = Image.open(ps[0]).convert('RGB'); cam = gradcam(im); out = overlay(im, cam)
    out.save(REPORTS/'gradcam_demo.png'); print('[OK] gradcam_demo.png')
