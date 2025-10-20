# scripts/generate_synthetic_reports.py
import numpy as np, random
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont
import matplotlib.pyplot as plt

BASE = Path(__file__).resolve().parents[1]
REPORTS = BASE / "reports"
DATA = BASE / "data" / "demo_images"
REPORTS.mkdir(parents=True, exist_ok=True)
DATA.mkdir(parents=True, exist_ok=True)

def load_font(size=22):
    for p in [
        "/System/Library/Fonts/Supplemental/Arial Unicode.ttf",   # macOS
        "/System/Library/Fonts/Supplemental/DejaVuSans.ttf",
        "/Library/Fonts/Arial Unicode.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",   # Linux
        "C:/Windows/Fonts/arial.ttf",                             # Windows
    ]:
        try:
            return ImageFont.truetype(p, size)
        except Exception:
            pass
    return ImageFont.load_default()

def gen_dog_image(seed=0, size=(512, 384), label="Dog"):
    random.seed(seed); np.random.seed(seed)
    W, H = size
    img = Image.new("RGB", size, (230, 235, 245))
    draw = ImageDraw.Draw(img)
    # background
    for _ in range(30):
        x0 = random.randint(0, W-50); y0 = random.randint(0, H-30)
        x1 = x0 + random.randint(20, 120); y1 = y0 + random.randint(10, 80)
        draw.rectangle([x0,y0,x1,y1], outline=(180, 190, 210), width=1)
    # abstract dog
    cx, cy = int(W*0.35), int(H*0.55)
    r1, r2, r3 = 45, 30, 18
    draw.ellipse([cx-r1, cy-r1, cx+r1, cy+r1], fill=(130, 140, 180))
    draw.ellipse([cx+60-r2, cy-20-r2, cx+60+r2, cy-20+r2], fill=(130, 140, 180))
    draw.ellipse([cx+95-r3, cy-25-r3, cx+95+r3, cy-25+r3], fill=(130, 140, 180))
    draw.rectangle([cx-45, cy, cx+130, cy+35], fill=(120,130,170))
    draw.polygon([(cx-20, cy-50), (cx-35, cy-80), (cx-5, cy-70)], fill=(110,120,160))
    draw.line([(cx+130, cy+10), (cx+150, cy-20)], fill=(110,120,160), width=8)
    draw.text((10, 10), f"{label}", fill=(40,40,60), font=load_font(22))
    return img

# ---- demo images
for i in range(12):
    gen_dog_image(seed=10+i, label=f"Dog #{i+1}").save(DATA / f"dog_{i+1:02d}.png")

def save_collage():
    imgs = [gen_dog_image(seed=i) for i in range(4)]
    W,H = imgs[0].size
    grid = Image.new("RGB", (W*2, H*2), (15, 20, 30))
    for pos, im in zip([(0,0),(W,0),(0,H),(W,H)], imgs):
        grid.paste(im, pos)
    grid.save(REPORTS / "dogs_collage.png")

def save_class_balance():
    breeds = ["Beagle", "Husky", "Labrador", "Pug", "Shepherd"]
    counts_train = [120, 60, 180, 40, 100]
    counts_val   = [30, 12, 40, 8, 22]
    x = np.arange(len(breeds)); width = 0.35
    fig = plt.figure(figsize=(7,4))
    plt.bar(x - width/2, counts_train, width, label="train")
    plt.bar(x + width/2, counts_val, width, label="val")
    plt.xticks(x, breeds, rotation=15)
    plt.title("Розподіл порід (train/val)")
    plt.ylabel("Кількість"); plt.legend(); plt.tight_layout()
    fig.savefig(REPORTS / "class_balance.png", dpi=200); plt.close(fig)

def save_subgroup_balance():
    sub = ["Day", "Night"]; train = [380, 50]; test = [60, 40]
    x = np.arange(len(sub)); width = 0.35
    fig = plt.figure(figsize=(6,4))
    plt.bar(x - width/2, train, width, label="train")
    plt.bar(x + width/2, test,  width, label="test")
    plt.xticks(x, sub); plt.title("Підгрупи: День vs Ніч (train/test)")
    plt.ylabel("Кількість"); plt.legend(); plt.tight_layout()
    fig.savefig(REPORTS / "subgroup_day_night.png", dpi=200); plt.close(fig)

def save_duplicates_demo():
    im1 = gen_dog_image(seed=7, label="Dog (train)")
    im2 = gen_dog_image(seed=8, label="Dog (test)")
    W,H = im1.size
    canvas = Image.new("RGB", (W*2+40, H), (230,235,245))
    canvas.paste(im1, (0,0)); canvas.paste(im2, (W+40,0))
    draw = ImageDraw.Draw(canvas)
    draw.line([(W, H//2), (W+40, H//2)], fill=(200,40,40), width=6)
    draw.text((W//2-120, H-40), "Майже дублікати → leakage",
              fill=(180,40,40), font=load_font(24))
    canvas.save(REPORTS / "duplicates_demo.png")

def save_bboxes_demo():
    base = gen_dog_image(seed=11, label="Dog"); W,H = base.size
    good = base.copy(); ImageDraw.Draw(good).rectangle(
        [int(W*0.25), int(H*0.35), int(W*0.8), int(H*0.8)],
        outline=(60,200,80), width=5)
    bad = base.copy(); ImageDraw.Draw(bad).rectangle(
        [int(W*0.05), int(H*0.15), int(W*0.95), int(H*0.4)],
        outline=(220,60,60), width=5)
    canvas = Image.new("RGB", (W*2+30, H), (15,20,30))
    canvas.paste(good, (0,0)); canvas.paste(bad, (W+30,0))
    d = ImageDraw.Draw(canvas); f = load_font(24)
    d.text((20, 10), "GOOD bbox", fill=(120,220,140), font=f)
    d.text((W+50, 10), "BAD bbox",  fill=(240,120,120), font=f)
    canvas.save(REPORTS / "bboxes_good_bad.png")

def save_augment_demo():
    base = gen_dog_image(seed=21, label="Dog (orig)"); W,H = base.size
    rot = base.rotate(12, expand=True, fillcolor=(230,235,245)).resize((W,H))
    bright = Image.fromarray(np.clip(np.asarray(base)*1.25,0,255).astype(np.uint8))
    flip = base.transpose(Image.FLIP_LEFT_RIGHT)
    grid = Image.new("RGB", (W*2+20, H*2+20), (15,20,30))
    grid.paste(base, (0,0)); grid.paste(rot, (W+20,0))
    grid.paste(bright,(0,H+20)); grid.paste(flip,(W+20,H+20))
    d = ImageDraw.Draw(grid); f = load_font(22)
    d.text((10,10), "ORIG",            fill=(230,230,240), font=f)
    d.text((W+30,10),"ROTATE +12°",    fill=(230,230,240), font=f)
    d.text((10,H+30),"BRIGHTNESS +25%",fill=(230,230,240), font=f)
    d.text((W+30,H+30),"H-FLIP",       fill=(230,230,240), font=f)
    grid.save(REPORTS / "augment_before_after.png")

def save_sizes_and_aspects():
    rng = np.random.default_rng(42); n = 80
    widths  = rng.integers(320, 1920, size=n)
    heights = rng.integers(240, 1440, size=n)
    aspect  = widths / heights
    fig=plt.figure(figsize=(6.8,4.6))
    plt.boxplot([widths,heights], tick_labels=['Ширина','Висота'])
    plt.title("Boxplot розмірів"); plt.tight_layout()
    fig.savefig(REPORTS/"boxplot_sizes.png", dpi=200); plt.close(fig)
    fig=plt.figure(figsize=(6.8,4.6))
    plt.hist(aspect, bins=20)
    plt.title("Розподіл співвідношення сторін W/H"); plt.tight_layout()
    fig.savefig(REPORTS/"hist_aspect_ratio.png", dpi=200); plt.close(fig)

def average_hash(img, hash_size=8):
    g = img.convert("L").resize((hash_size, hash_size))
    arr = np.array(g, dtype=np.float32); mean = arr.mean()
    return (arr > mean).flatten()

def save_phash_heatmap():
    def synth(seed, size=(128,96)):
        rng = np.random.default_rng(seed)
        arr = rng.normal(127, 40, (size[1], size[0])).clip(0,255).astype(np.uint8)
        x0 = rng.integers(10, size[0]//2); y0 = rng.integers(10, size[1]//2)
        w  = rng.integers(20, size[0]//2); h  = rng.integers(15, size[1]//2)
        arr[y0:y0+h, x0:x0+w] = (arr[y0:y0+h, x0:x0+w]*0.5 + 127).astype(np.uint8)
        return Image.fromarray(arr, mode="L").convert("RGB")
    imgs = [synth(100+i) for i in range(12)]
    hashes = [average_hash(im) for im in imgs]
    D = np.zeros((len(imgs), len(imgs)), dtype=int)
    for i in range(len(imgs)):
        for j in range(len(imgs)):
            D[i,j] = np.sum(hashes[i] != hashes[j])
    fig = plt.figure(figsize=(6.5,5.2))
    plt.imshow(D, interpolation="nearest"); plt.title("pHash: матриця Hamming-відстаней")
    plt.xlabel("Зразок"); plt.ylabel("Зразок"); plt.colorbar(); plt.tight_layout()
    fig.savefig(REPORTS/"phash_heatmap.png", dpi=200); plt.close(fig)

if __name__ == "__main__":
    save_collage()
    save_class_balance()
    save_subgroup_balance()
    save_duplicates_demo()
    save_bboxes_demo()
    save_augment_demo()
    save_sizes_and_aspects()
    save_phash_heatmap()
    print("[OK] Згенеровано синтетичні PNG у reports/ та демо-кадри у data/demo_images/")
