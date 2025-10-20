# streamlit/app.py
import streamlit as st
from pathlib import Path

st.set_page_config(page_title="EDA для КЗ (Dogs)", page_icon="🐶", layout="wide")# --- Inference utils (всередині app.py, без зовнішніх імпортів) ---
import io, numpy as np
from PIL import Image
import torch, torch.nn.functional as F
import torchvision.transforms as T
from torchvision import models
import matplotlib.cm as cm

@st.cache_resource
def load_model_and_names(device:str="cpu"):
    # ResNet18 з вагами ImageNet
    m = models.resnet18(weights=models.ResNet18_Weights.DEFAULT).to(device).eval()
    # назви класів ImageNet
    names = models.ResNet18_Weights.DEFAULT.meta["categories"]
    return m, names

class SimpleGradCAM:
    """Grad-CAM без застарілих backward hooks: forward_hook + out.register_hook"""
    def __init__(self, model, target_layer_name="layer4"):
        self.model = model.eval()
        self.target_layer_name = target_layer_name
        self.activ, self.grads = None, None
        layer = self._get_module_by_name(model, target_layer_name)
        layer.register_forward_hook(self._fwd_hook)

    def _get_module_by_name(self, model, name):
        m = model
        for p in name.split('.'):
            m = getattr(m, p)
        return m

    def _fwd_hook(self, module, inp, out):
        self.activ = out
        self.grads = None
        def _save_grad(g): self.grads = g
        out.register_hook(_save_grad)

    def __call__(self, logits, class_idx:int):
        assert logits.requires_grad, "logits мають вимагати градієнти (не використовуйте no_grad)."
        self.model.zero_grad(set_to_none=True)
        logits[:, class_idx].sum().backward()
        A, dA = self.activ, self.grads            # [B,C,H,W]
        w = dA.mean(dim=(2,3), keepdim=True)      # [B,C,1,1]
        cam = (w * A).sum(dim=1, keepdim=True)    # [B,1,H,W]
        cam = F.relu(cam)
        cam = (cam - cam.amin((2,3),True)) / (cam.amax((2,3),True) - cam.amin((2,3),True) + 1e-8)
        return cam[0,0].detach().cpu().numpy()    # [H,W] в [0,1]

def overlay_cam_on_image(img_pil: Image.Image, cam: np.ndarray, alpha: float = 0.35, cmap_name="jet"):
    img = img_pil.convert("RGB")
    W,H = img.size
    cam_img = Image.fromarray((cam*255).astype(np.uint8)).resize((W,H), Image.BILINEAR)
    cmap = cm.get_cmap(cmap_name)
    cam_rgb = (cmap(np.array(cam_img)/255.0)[:,:,:3]*255).astype(np.uint8)
    return Image.blend(img, Image.fromarray(cam_rgb), alpha=alpha)

preproc = T.Compose([
    T.Resize(256),
    T.CenterCrop(224),
    T.ToTensor(),
    T.Normalize(mean=[0.485,0.456,0.406], std=[0.229,0.224,0.225]),
])

def run_inference_on_pil(img_pil: Image.Image, device="cpu", target_layer="layer4"):
    model, class_names = load_model_and_names(device)
    x = preproc(img_pil).unsqueeze(0).to(device)
    # ВАЖЛИВО: без no_grad — нам потрібні градієнти
    cam_engine = SimpleGradCAM(model, target_layer)
    logits = model(x)                       # [1,1000], requires_grad=True
    probs = logits.softmax(dim=1)[0].detach().cpu().numpy()
    top5_idx = probs.argsort()[-5:][::-1]
    top5 = [(class_names[i], float(probs[i])) for i in top5_idx]
    top1_idx = int(top5_idx[0])
    cam = cam_engine(logits, top1_idx)
    cam_img = overlay_cam_on_image(img_pil, cam, alpha=0.40)
    return {"top5": top5, "top1": (class_names[top1_idx], float(probs[top1_idx]))}, cam_img

st.title("EDA для Комп'ютерного Зору (Dogs): інтерактивний перегляд")

root = Path(__file__).resolve().parents[1]
reports = root / "reports"

st.sidebar.header("Навігація")
section = st.sidebar.radio("Обрати розділ:", [
    "Огляд", "Баланс класів", "День/Ніч",
    "Boxplot розмірів", "Розподіл W/H", "pHash heatmap",
    "Аугментації", "Дублікат/Leakage", "Good vs Bad BBox",
     "Розпізнавання собак" 
])

def show_image_safe(path: Path, caption: str = "", warn_if_missing: bool = True):
    if path.exists():
        st.image(path, caption=caption, use_container_width=True)
    else:
        if warn_if_missing:
            st.warning(f"Файл не знайдено: `{path}`. Спочатку згенеруйте його скриптом у `scripts/`.")

if section == "Огляд":
    st.markdown(
        "**Що це:** Візуалізація ключових графіків EDA, які ви використовуєте у презентації.\n\n"
        "**Навіщо:** швидко показати дисбаланси, спліти, ризики дублювання та якість анотацій.\n\n"
        "**Як працювати:** оберіть розділ зліва, переглядайте графіки, ставте запитання класу."
    )
    show_image_safe(reports / "dogs_collage.png", "Демо-колаж (синтетичні 'собаки')")

elif section == "Баланс класів":
    st.header("Розподіл порід (train/val)")
    show_image_safe(reports / "class_balance.png")
    st.info("Розкажіть про дисбаланс класів та вплив на метрики: accuracy вводить в оману, дивимось на F1/PR-AUC.")

elif section == "День/Ніч":
    st.header("Підгрупи: День vs Ніч (train/test)")
    show_image_safe(reports / "subgroup_day_night.png")
    st.warning("Нерівномірність підгруп → ризик несправедливості та деградації якості у нічних умовах.")

elif section == "Boxplot розмірів":
    st.header("Boxplot розмірів зображень (пікселі)")
    show_image_safe(reports / "boxplot_sizes.png")
    st.caption("Визначте політику ресайзу/паддингу: спільний розмір або динамічна зміна розміру.")

elif section == "Розподіл W/H":
    st.header("Розподіл співвідношення сторін (W/H)")
    show_image_safe(reports / "hist_aspect_ratio.png")
    st.caption("Сильно різні аспекти можуть спотворювати об’єкти при ресайзі — оберіть підхід.")
    
elif section == "pHash heatmap":
    st.header("pHash: матриця Hamming-відстаней")
    show_image_safe(reports / "phash_heatmap.png")
    st.info("Темні кластери = схожі кадри. Перевіряйте, щоб одна сцена не опинилась і в train, і в test (leakage).")

elif section == "Аугментації":
    st.header("Аугментації (до/після)")
    show_image_safe(reports / "augment_before_after.png")
    st.caption("DO: легкі реалістичні перетворення. DON'T: спотворення сенсу (текст/знаки/обличчя).")

elif section == "Дублікат/Leakage":
    st.header("Приклад майже-дублікатів (leakage)")
    show_image_safe(reports / "duplicates_demo.png")
    st.error("Leakage = ілюзія високих метрик. Видалити дублікати або забезпечити, щоб одна сцена не потрапляла в різні спліти.")

elif section == "Good vs Bad BBox":
    st.header("Якість розмітки: Good vs Bad BBox")
    show_image_safe(reports / "bboxes_good_bad.png")
    st.info("Погані рамки вчать модель помилятись. Аудитуйте анотації та готуйте інструкції для розмітників.")

elif section == "Розпізнавання собак":
    st.header("Розпізнавання + Grad-CAM")

    colL, colR = st.columns([1,1])

    with colL:
        st.write("1) Завантажте файл **або** виберіть приклад із `data/real_dogs`")
        up = st.file_uploader("Завантажити зображення", type=["jpg","jpeg","png"])
        sample_dir = root / "data" / "real_dogs"
        samples = sorted([p for p in sample_dir.glob("*.*") if p.suffix.lower() in [".jpg",".jpeg",".png"]])
        sample_name = st.selectbox("Або оберіть приклад:", ["(нема)"] + [p.name for p in samples])
        run = st.button("Розпізнати")

    if run:
        try:
            if up is not None:
                img = Image.open(io.BytesIO(up.read())).convert("RGB")
                shown_name = up.name
            elif sample_name != "(нема)":
                img = Image.open(sample_dir / sample_name).convert("RGB")
                shown_name = sample_name
            else:
                st.warning("Спочатку завантажте або оберіть зразок.")
                st.stop()

            with st.spinner("Інференс..."):
                info, cam_img = run_inference_on_pil(img, device="cpu", target_layer="layer4")

            with colL:
                st.subheader("Оригінал")
                st.image(img, use_container_width=True, caption=shown_name)

            with colR:
                st.subheader("Grad-CAM")
                st.image(cam_img, use_container_width=True, caption="Важливі регіони для top-1")

            st.markdown("### Top-5 передбачень")
            for name, prob in info["top5"]:
                st.write(f"- **{name}** — {prob:.3f}")

            st.info(
                "Пояснення для студентів: теплокарта показує, **де** модель шукала підказки. "
                "Це не «магія», а похідні по активаціях останніх шарів CNN."
            )
        except Exception as e:
            st.exception(e)
            st.error("Помилка інференсу. Переконайтесь, що встановлені torch/torchvision і є інтернет для ваг.")
