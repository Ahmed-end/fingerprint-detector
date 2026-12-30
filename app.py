"""Demo: upload a fingerprint, get the class and a Grad-CAM heatmap."""
import gradio as gr
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from common import BORDER, CLASSES, build_model, preprocess

model = build_model()
model.load_state_dict(torch.load("model.pt", map_location="cpu"))
model.eval()


def predict(img):
    if img is None:
        return {}, None
    maps = []
    hook = model.layer4.register_forward_hook(lambda m, i, o: maps.append(o))
    logits = model(preprocess(img).unsqueeze(0))
    hook.remove()
    probs = logits.softmax(1)[0]
    grad = torch.autograd.grad(logits[0, probs.argmax()], maps[0])[0]
    cam = F.relu((grad.mean((2, 3), keepdim=True) * maps[0]).sum(1, keepdim=True))

    gray = img.convert("L")
    gray = gray.crop((BORDER, BORDER, gray.width - BORDER, gray.height - BORDER))
    cam = F.interpolate(cam, size=(gray.height, gray.width), mode="bilinear")[0, 0]
    cam = (cam / (cam.max() + 1e-8)).detach().numpy()[..., None]
    base = np.repeat(np.array(gray, dtype=np.float32)[..., None], 3, axis=2)
    red = np.array([255, 0, 0], dtype=np.float32)
    overlay = base * (1 - 0.5 * cam) + red * 0.5 * cam
    big = Image.fromarray(overlay.astype(np.uint8)).resize((gray.width * 4, gray.height * 4))
    return {c: float(p) for c, p in zip(CLASSES, probs.detach())}, big


gr.Interface(
    fn=predict,
    inputs=gr.Image(type="pil", label="Fingerprint"),
    outputs=[gr.Label(label="Prediction"), gr.Image(label="Where the model looked")],
    title="Fingerprint Alteration Detector",
).launch()
