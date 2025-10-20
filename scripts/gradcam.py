# scripts/gradcam.py
import torch
import torch.nn.functional as F
from PIL import Image
import numpy as np

class GradCAM:
    """
    Простий Grad-CAM:
      - чіпляємо forward/backward hooks на target_layer
      - робимо backward по логіту обраного класу
      - обчислюємо CAM: ReLU(sum_k (w_k * A_k)), де w_k = avg_pool(dA_k)
    """
    def __init__(self, model, target_layer: str):
        self.model = model.eval()
        self.target_layer_name = target_layer
        self.activations = None   # A
        self.gradients = None     # dA

        module = self._get_module_by_name(self.model, target_layer)
        module.register_forward_hook(self._forward_hook)
        # backward_hook застарілий у нових torch, але тут ок для простого кейсу:
        module.register_backward_hook(self._backward_hook)

    def _get_module_by_name(self, model, name: str):
        # Підтримує шлях типу 'layer4' або 'layer4.1.conv2'
        m = model
        for part in name.split('.'):
            m = getattr(m, part)
        return m

    def _forward_hook(self, module, inp, out):
        # out: [B, C, H, W]
        self.activations = out

    def _backward_hook(self, module, grad_in, grad_out):
        # grad_out[0]: [B, C, H, W]
        self.gradients = grad_out[0]

    def __call__(self, logits: torch.Tensor, class_idx: int):
        """
        logits: [B, num_classes] — ОТРИМАНИЙ БЕЗ no_grad!
        class_idx: індекс класу, по якому обчислюємо CAM
        return: numpy [H, W] у [0,1]
        """
        assert logits.requires_grad, "logits мають вимагати градієнти (обчислюйте їх без no_grad)!"
        self.model.zero_grad(set_to_none=True)
        score = logits[:, class_idx].sum()
        score.backward(retain_graph=False)

        A = self.activations       # [B,C,H,W]
        dA = self.gradients        # [B,C,H,W]
        # безпека
        if A is None or dA is None:
            raise RuntimeError("GradCAM: немає активацій або градієнтів. Перевірте target_layer і backward().")

        # w_k = mean over (H,W)
        weights = dA.mean(dim=(2,3), keepdim=True)     # [B,C,1,1]
        cam = (weights * A).sum(dim=1, keepdim=True)   # [B,1,H,W]
        cam = F.relu(cam)

        # нормалізуємо у [0,1]
        cam_min = cam.amin(dim=(2,3), keepdim=True)
        cam_max = cam.amax(dim=(2,3), keepdim=True)
        cam = (cam - cam_min) / (cam_max - cam_min + 1e-8)
        return cam[0,0].detach().cpu().numpy()         # [H, W]


def overlay_cam_on_image(img_pil: Image.Image, cam: np.ndarray, alpha: float = 0.35, colormap: str = "jet") -> Image.Image:
    """
    Накладає CAM-карту (H,W у [0,1]) поверх RGB-зображення PIL.
    alpha — прозорість теплової карти.
    colormap — 'jet' або інший, що підтримує matplotlib (використаємо через numpy).
    """
    import matplotlib.cm as cm

    img = img_pil.convert("RGB")
    W, H = img.size
    # CAM може мати інший розмір — масштабуємо до (W,H)
    cam_img = Image.fromarray((cam * 255).astype(np.uint8)).resize((W, H), resample=Image.BILINEAR)

    cmap = cm.get_cmap(colormap)
    cam_color = (cmap(np.array(cam_img)/255.0)[:, :, :3] * 255).astype(np.uint8)  # RGB
    cam_color_pil = Image.fromarray(cam_color)

    blended = Image.blend(img, cam_color_pil, alpha=alpha)
    return blended
