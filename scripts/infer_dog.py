# scripts/infer_dog.py
import argparse
from pathlib import Path
from PIL import Image
import torch
from torchvision import models, transforms

# Дозволяємо запуск як "python -m scripts.infer_dog ..." (рекомендовано)
# або як "python scripts/infer_dog.py ..." (теж буде працювати)
try:
    from scripts.gradcam import GradCAM, overlay_cam_on_image
except Exception:
    import sys
    sys.path.append(str(Path(__file__).resolve().parents[1]))
    from scripts.gradcam import GradCAM, overlay_cam_on_image

def load_model(device: torch.device):
    """
    ResNet18 з ImageNet вагами (якщо є інтернет). Якщо ні — завантажиться без ваг.
    """
    try:
        weights = models.ResNet18_Weights.DEFAULT
        model = models.resnet18(weights=weights)
        class_names = weights.meta.get("categories", None)
    except Exception:
        model = models.resnet18(weights=None)
        class_names = None

    model.eval().to(device)
    return model, class_names

def preprocess_image(image_path: Path, device: torch.device):
    img = Image.open(image_path).convert("RGB")
    tfm = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),  # [0,1]
        transforms.Normalize(mean=[0.485,0.456,0.406], std=[0.229,0.224,0.225]),
    ])
    t = tfm(img).unsqueeze(0).to(device)  # [1,3,224,224]
    return img, t

def run_inference(image_path: Path, out_path: Path, target_layer: str = "layer4"):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, class_names = load_model(device)
    img_pil, t = preprocess_image(image_path, device)

    # 1) ПРОХІД БЕЗ ГРАДІЄНТІВ: для ймовірностей/топів
    with torch.no_grad():
        logits = model(t)
        probs = torch.softmax(logits, dim=1)[0]
        top5 = torch.topk(probs, k=5)
        top1_idx = int(top5.indices[0])
        top5_list = [(int(i), float(p)) for i, p in zip(top5.indices.tolist(), top5.values.tolist())]

    # 2) ПРОХІД З ГРАДІЄНТАМИ: спеціально для Grad-CAM
    cam_engine = GradCAM(model, target_layer=target_layer)
    model.zero_grad(set_to_none=True)
    logits_cam = model(t)                # УВАГА: без no_grad
    cam = cam_engine(logits_cam, top1_idx)  # [H,W] у [0,1]

    # Накладаємо теплову карту
    blended = overlay_cam_on_image(img_pil, cam, alpha=0.35, colormap="jet")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    blended.save(out_path)

    # Текстовий підпис
    if class_names:
        top5_named = [(class_names[i], p) for i, p in top5_list]
        top1_name = class_names[top1_idx]
    else:
        top5_named = top5_list
        top1_name = str(top1_idx)

    return {
        "input": str(image_path),
        "saved_cam": str(out_path),
        "top1": {"idx_or_name": top1_name, "prob": float(top5_list[0][1])},
        "top5": top5_named,
        "target_layer": target_layer,
        "device": str(device),
    }

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", type=str, required=True, help="Шлях до зображення (JPEG/PNG)")
    ap.add_argument("--out", type=str, required=True, help="Куди зберегти Grad-CAM PNG")
    ap.add_argument("--layer", type=str, default="layer4", help="Шар для Grad-CAM (напр., 'layer4' або 'layer4.1.conv2')")
    args = ap.parse_args()

    info = run_inference(Path(args.image), Path(args.out), target_layer=args.layer)
    print("=== Grad-CAM OK ===")
    for k, v in info.items():
        print(f"{k}: {v}")

if __name__ == "__main__":
    main()
