"""Grad-CAM heat maps for the fine-tuned SimCLR model (100% labels, first seed), PyTorch."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from common import (DEVICE, SHORT_NAMES, build_backbone, build_classifier_head, class_names,  # noqa: E402
                    load_data, normalize, out, to_tensor)


def gradcam(bb, head, img_uint8):
    feats = {}

    def hook(_m, _i, o):
        o.retain_grad()
        feats["a"] = o

    h = bb.features[-1].register_forward_hook(hook)  # last conv block (1280 channels)
    x = normalize(to_tensor(img_uint8[None]))
    logits = head(bb(x))
    prob = F.softmax(logits, 1)[0]
    c = int(prob.argmax())
    bb.zero_grad()
    head.zero_grad()
    logits[0, c].backward()
    h.remove()
    a, g = feats["a"][0], feats["a"].grad[0]
    w = g.mean(dim=(1, 2), keepdim=True)
    cam = F.relu((w * a).sum(0))
    cam = cam / (cam.max() + 1e-8)
    cam = F.interpolate(cam[None, None], size=img_uint8.shape[:2], mode="bilinear", align_corners=False)[0, 0]
    return cam.detach().cpu().numpy(), c, float(prob[c])


def main():
    data = load_data()
    names = [SHORT_NAMES.get(c, c) for c in class_names()]
    bb = build_backbone(None)
    bb.load_state_dict(torch.load(out("models", "ft_simclr_backbone.pt"), map_location=DEVICE))
    head = build_classifier_head(len(names))
    head.load_state_dict(torch.load(out("models", "ft_simclr_head.pt"), map_location=DEVICE))
    bb.eval()
    head.eval()

    fig, axes = plt.subplots(2, 5, figsize=(13, 5.8))
    for i, ax in enumerate(axes.flat):
        idx = np.where(data["y_test"] == i)[0][0]
        img = data["x_test"][idx]
        cam, c, p = gradcam(bb, head, img)
        ax.imshow(img)
        ax.imshow(cam, cmap="jet", alpha=0.4)
        ax.set_title(f"True: {names[i]}\nPred: {names[c]} ({p:.2f})", fontsize=8,
                     color="#191919" if c == i else "#dc3c3d")
        ax.axis("off")
    fig.suptitle("Grad-CAM, SimCLR (ours) fine-tuned with 100% labels: one test image per class", fontsize=11)
    fig.savefig(out("figures", "fig_gradcam_simclr.png"), dpi=300, bbox_inches="tight")


if __name__ == "__main__":
    main()
