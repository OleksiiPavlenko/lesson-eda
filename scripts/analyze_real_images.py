# scripts/analyze_real_images.py
# -*- coding: utf-8 -*-
"""
РЕАЛЬНИЙ EDA ДЛЯ ЗОБРАЖЕНЬ (Dogs)
---------------------------------
Що робить скрипт:
1) Завантажує всі картинки з data/real_dogs/.
2) Рахує базову статистику розмірів (ширини/висоти), зберігає:
   - reports/real_boxplot_sizes.png
   - reports/real_hist_aspect_ratio.png
3) Будує теплову карту схожості зображень за SSIM:
   - reports/real_ssim_heatmap.png
   (попередньо нормалізує кожне фото до 256x256, grayscale, з паддингом)
4) Пише короткий текстовий звіт у:
   - reports/REAL_ANALYSIS_README.txt

Залежності: numpy, pillow, matplotlib, scikit-image
(див. requirements.txt у вашому проєкті)
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import List, Tuple

import numpy as np
from PIL import Image
import matplotlib.pyplot as plt

# SSIM + утиліти для нормалізації розміру
from skimage.metrics import structural_similarity as ssim
from skimage.transform import resize
from skimage.color import rgb2gray

# ────────────────────────────────────────────────────────────────────────────
# ШЛЯХИ
# ────────────────────────────────────────────────────────────────────────────
BASE = Path(__file__).resolve().parents[1]
DATA_DIR = BASE / "data" / "real_dogs"
REPORTS = BASE / "reports"
REPORTS.mkdir(parents=True, exist_ok=True)

# Базовий розмір для коректного SSIM (однаковий для всіх)
SSIM_SIZE: Tuple[int, int] = (256, 256)  # (height, width)

# ────────────────────────────────────────────────────────────────────────────
# ЗАВАНТАЖЕННЯ ЗОБРАЖЕНЬ
# ────────────────────────────────────────────────────────────────────────────
def load_images(folder: Path) -> List[np.ndarray]:
    """
    Читає всі зображення з вказаного каталогу у форматі numpy (uint8).
    Підтримувані розширення: .jpeg .jpg .png
    """
    if not folder.exists():
        raise FileNotFoundError(f"Не знайдено папку з даними: {folder}")

    exts = (".jpeg", ".jpg", ".png")
    files = sorted([p for p in folder.iterdir() if p.suffix.lower() in exts])

    imgs: List[np.ndarray] = []
    for p in files:
        try:
            im = Image.open(p).convert("RGB")
            imgs.append(np.array(im))  # H x W x 3, uint8
        except Exception as e:
            print(f"[WARN] Не вдалося прочитати {p.name}: {e}")
            continue

    if not imgs:
        raise RuntimeError(f"У {folder} немає придатних зображень {exts}")

    print(f"[INFO] Завантажено зображень: {len(imgs)}")
    return imgs

# ────────────────────────────────────────────────────────────────────────────
# БАЗОВА СТАТИСТИКА РОЗМІРІВ
# ────────────────────────────────────────────────────────────────────────────
def save_boxplot_sizes(widths: np.ndarray, heights: np.ndarray) -> None:
    """
    Зберігає boxplot ширин та висот реальних зображень.
    Matplotlib 3.9+: використовуємо tick_labels замість labels.
    """
    fig = plt.figure(figsize=(6.8, 4.6))
    plt.boxplot([widths, heights], tick_labels=["Ширина", "Висота"])
    plt.title("Boxplot розмірів зображень (пікселі)")
    plt.ylabel("Пікселі")
    plt.tight_layout()
    out = REPORTS / "real_boxplot_sizes.png"
    fig.savefig(out, dpi=200)
    plt.close(fig)
    print(f"[OK] Збережено: {out.name}")

def save_hist_aspect_ratio(aspect: np.ndarray) -> None:
    """
    Зберігає гістограму співвідношення сторін (W/H) реальних зображень.
    """
    fig = plt.figure(figsize=(6.8, 4.6))
    plt.hist(aspect, bins=20)
    plt.title("Розподіл співвідношення сторін (W/H)")
    plt.xlabel("W/H")
    plt.ylabel("Кількість зображень")
    plt.tight_layout()
    out = REPORTS / "real_hist_aspect_ratio.png"
    fig.savefig(out, dpi=200)
    plt.close(fig)
    print(f"[OK] Збережено: {out.name}")

# ────────────────────────────────────────────────────────────────────────────
# НОРМАЛІЗАЦІЯ ДЛЯ SSIM (щоб уникнути ValueError різних розмірів)
# ────────────────────────────────────────────────────────────────────────────
def to_ssim_gray(im_np: np.ndarray) -> np.ndarray:
    """
    Приводить RGB-зображення до формату для SSIM:
    - grayscale float у [0..255]
    - масштабування із ЗБЕРЕЖЕННЯМ пропорцій
    - паддинг до точного розміру SSIM_SIZE сірим фоном (0.5)
    """
    # -> grayscale [0..1] float
    if im_np.ndim == 3:
        g = rgb2gray(im_np / 255.0)
    else:
        # вже sRGB у відтінках сірого
        g = (im_np.astype(np.float32) / 255.0)

    h, w = g.shape
    th, tw = SSIM_SIZE
    scale = min(tw / w, th / h)
    new_w, new_h = int(round(w * scale)), int(round(h * scale))

    # антиаліасинг для якісного ресайзу
    g_resized = resize(g, (new_h, new_w), anti_aliasing=True, preserve_range=True)

    # паддинг сірим фоном (0.5)
    canvas = np.full(SSIM_SIZE, 0.5, dtype=np.float32)
    y0 = (th - new_h) // 2
    x0 = (tw - new_w) // 2
    canvas[y0:y0 + new_h, x0:x0 + new_w] = g_resized.astype(np.float32)

    return (canvas * 255.0).astype(np.float32)  # 0..255 для data_range=255

def save_ssim_heatmap(imgs: List[np.ndarray]) -> None:
    """
    Будує теплову карту SSIM (0..1) для реальних зображень.
    """
    ssim_ready = [to_ssim_gray(img) for img in imgs]
    n = len(ssim_ready)
    D = np.zeros((n, n), dtype=np.float32)

    for i in range(n):
        for j in range(n):
            D[i, j] = ssim(ssim_ready[i], ssim_ready[j], data_range=255)

    fig = plt.figure(figsize=(6.8, 5.4))
    plt.imshow(D, cmap="viridis", vmin=0.0, vmax=1.0, interpolation="nearest")
    plt.title("SSIM heatmap (нормалізовані розміри, grayscale)")
    plt.colorbar(label="SSIM (0..1)")
    plt.xlabel("Зразок")
    plt.ylabel("Зразок")
    plt.tight_layout()
    out = REPORTS / "real_ssim_heatmap.png"
    fig.savefig(out, dpi=200)
    plt.close(fig)
    print(f"[OK] Збережено: {out.name}")

# ────────────────────────────────────────────────────────────────────────────
# ТЕКСТОВЕ РЕЗЮМЕ ДЛЯ ПРЕЗЕНТАЦІЇ / НАГАДУВАННЯ
# ────────────────────────────────────────────────────────────────────────────
def write_text_summary(imgs: List[np.ndarray], widths: np.ndarray, heights: np.ndarray, aspect: np.ndarray) -> None:
    """
    Пише файл reports/REAL_ANALYSIS_README.txt з коротким описом того,
    що було зроблено, і куди дивитися у презентації.
    """
    out = REPORTS / "REAL_ANALYSIS_README.txt"

    def fmt(x: float) -> str:
        return f"{x:.2f}"

    text = []
    text.append("EDA реальних зображень (Dogs)\n")
    text.append("Що згенеровано:\n")
    text.append(" - real_boxplot_sizes.png — розподіл ширини/висоти (boxplot)\n")
    text.append(" - real_hist_aspect_ratio.png — гістограма співвідношення сторін (W/H)\n")
    text.append(" - real_ssim_heatmap.png — теплокарта SSIM (0..1) між усіма фото\n")
    text.append("\nБазова статистика:\n")
    text.append(f" - Кількість зображень: {len(imgs)}\n")
    text.append(f" - Ширина: mean={fmt(widths.mean())}, min={widths.min()}, max={widths.max()}\n")
    text.append(f" - Висота:  mean={fmt(heights.mean())}, min={heights.min()}, max={heights.max()}\n")
    text.append(f" - W/H:     mean={fmt(aspect.mean())}, min={fmt(aspect.min())}, max={fmt(aspect.max())}\n")
    text.append("\nЩо показувати на слайдах:\n")
    text.append(" 1) real_boxplot_sizes.png — аргумент для стратегії ресайзу/паддингу.\n")
    text.append(" 2) real_hist_aspect_ratio.png — чи є екстремальні формати (дуже вузькі/широкі кадри).\n")
    text.append(" 3) real_ssim_heatmap.png — групи схожих кадрів; допомагає ловити майже-дублікати/leakage.\n")

    out.write_text("".join(text), encoding="utf-8")
    print(f"[OK] Збережено: {out.name}")

# ────────────────────────────────────────────────────────────────────────────
# MAIN
# ────────────────────────────────────────────────────────────────────────────
def main() -> None:
    # 1) Завантажити зображення
    imgs = load_images(DATA_DIR)

    # 2) Розміри та аспект-рейшо
    sizes = np.array([[im.shape[1], im.shape[0]] for im in imgs], dtype=np.int32)  # (W, H)
    widths, heights = sizes[:, 0], sizes[:, 1]
    aspect = widths / heights

    # 3) Графіки з розмірами
    save_boxplot_sizes(widths, heights)
    save_hist_aspect_ratio(aspect)

    # 4) SSIM heatmap (із нормалізацією розміру)
    save_ssim_heatmap(imgs)

    # 5) Текстовий репорт-резюме
    write_text_summary(imgs, widths, heights, aspect)

    print("\n[DONE] Реальний EDA завершено. Перевірте папку 'reports/'.\n")

if __name__ == "__main__":
    main()
