#!/usr/bin/env python3
# -*- coding: utf-8 -*-
from pathlib import Path
import numpy as np
from PIL import Image
import torch, torchvision.transforms as T
from torchvision.models import resnet18, ResNet18_Weights
from sklearn.manifold import TSNE
import matplotlib.pyplot as plt, io
BASE = Path(__file__).resolve().parents[1]
DATA = BASE/'data'/'real_dogs'; REPORTS = BASE/'reports'; REPORTS.mkdir(parents=True, exist_ok=True)
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
weights = ResNet18_Weights.DEFAULT
model = resnet18(weights=weights).to(device).eval(); model.fc = torch.nn.Identity()
preprocess = weights.transforms()
def fig_bytes(fig,dpi=200): b=io.BytesIO(); fig.savefig(b,format='png',dpi=dpi); return b.getvalue()
def load(max_n=200):
    ps = sorted([p for p in DATA.iterdir() if p.suffix.lower() in ('.jpg','.jpeg','.png')])[:max_n]
    return [(p.name, Image.open(p).convert('RGB')) for p in ps]
@torch.no_grad()
def feats(items):
    F=[]; names=[]
    for n,im in items:
        x=preprocess(im).unsqueeze(0).to(device); f=model(x).squeeze().cpu().numpy()
        F.append(f); names.append(n)
    return np.stack(F), names
if __name__=='__main__':
    items = load()
    if not items: 
        print('Put images to data/real_dogs'); exit()
    X,names = feats(items)
    Z = TSNE(n_components=2, init='random', perplexity=min(30, len(names)//3+1), random_state=42).fit_transform(X)
    fig = plt.figure(figsize=(7,6)); plt.scatter(Z[:,0],Z[:,1],s=20,alpha=0.85); plt.tight_layout()
    (REPORTS/'resnet_tsne.png').write_bytes(fig_bytes(fig)); plt.close(fig)
    np.save(REPORTS/'resnet_feats.npy',X); np.save(REPORTS/'resnet_tsne.npy',Z)
    (REPORTS/'resnet_names.txt').write_text('\n'.join(names))
    print('[OK] t-SNE saved')
