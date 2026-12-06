"""FreshCheck tahmin modülü — sadece onnxruntime + Pillow + numpy (PyTorch gerekmez).

Ön işleme, eğitimdeki eval_tf ile birebir aynıdır:
    EXIF düzelt -> RGB -> Resize(kısa kenar 256, bilinear) -> CenterCrop(224) -> /255 -> Normalize(ImageNet)
"""
import json
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
from PIL import Image, ImageOps

BASE_DIR = Path(__file__).resolve().parent


def to_rgb(img: Image.Image) -> Image.Image:
    """Eğitimdeki preprocess.py ile aynı: EXIF yönü + şeffaf arka planı beyaza oturt."""
    img = ImageOps.exif_transpose(img)
    if img.mode in ("RGBA", "LA") or (img.mode == "P" and "transparency" in img.info):
        img = img.convert("RGBA")
        bg = Image.new("RGB", img.size, (255, 255, 255))
        bg.paste(img, mask=img.split()[-1])
        return bg
    return img.convert("RGB")


class FreshCheckModel:
    def __init__(self, config_path: Path = BASE_DIR / "config.json"):
        self.cfg = json.loads(Path(config_path).read_text(encoding="utf-8"))
        model_path = Path(self.cfg["model_path"])
        if not model_path.is_absolute():
            model_path = BASE_DIR / model_path
        self.session = ort.InferenceSession(str(model_path), providers=["CPUExecutionProvider"])
        self.input_name = self.session.get_inputs()[0].name
        self.classes = self.cfg["class_names"]
        self.mean = np.array(self.cfg["mean"], dtype=np.float32).reshape(3, 1, 1)
        self.std = np.array(self.cfg["std"], dtype=np.float32).reshape(3, 1, 1)

    def preprocess(self, img: Image.Image) -> np.ndarray:
        img = to_rgb(img)
        # torchvision T.Resize(256): kısa kenar 256, uzun kenar int() ile kesilir, bilinear
        short = self.cfg["resize_short_side"]
        w, h = img.size
        if w <= h:
            nw, nh = short, int(short * h / w)
        else:
            nw, nh = int(short * w / h), short
        img = img.resize((nw, nh), Image.Resampling.BILINEAR)
        # torchvision T.CenterCrop(224)
        cw, ch = self.cfg["input_size"]
        left, top = int(round((nw - cw) / 2.0)), int(round((nh - ch) / 2.0))
        img = img.crop((left, top, left + cw, top + ch))
        x = np.asarray(img, dtype=np.float32).transpose(2, 0, 1) / 255.0  # HWC -> CHW
        x = (x - self.mean) / self.std
        return x[np.newaxis].astype(np.float32)  # (1, 3, 224, 224)

    def predict(self, img: Image.Image) -> dict:
        t0 = time.perf_counter()
        logits = self.session.run(None, {self.input_name: self.preprocess(img)})[0][0]
        e = np.exp(logits - logits.max())
        probs = e / e.sum()
        idx = int(probs.argmax())
        durum_key, meyve_key = self.classes[idx].split("_", 1)  # "curuk_elma" -> ("curuk", "elma")
        guven = float(probs[idx])
        return {
            "sinif": self.classes[idx],
            "meyve": self.cfg["meyve_tr"].get(meyve_key, meyve_key),
            "durum": self.cfg["durum_tr"].get(durum_key, durum_key),
            "taze_mi": durum_key == "taze",
            "guven": round(guven, 4),
            "emin": guven >= self.cfg["confidence_threshold"],
            "tum_olasiliklar": {c: round(float(p), 4) for c, p in zip(self.classes, probs)},
            "sure_ms": round((time.perf_counter() - t0) * 1000, 1),
        }


if __name__ == "__main__":
    import sys
    model = FreshCheckModel()
    for p in sys.argv[1:]:
        print(p, json.dumps(model.predict(Image.open(p)), ensure_ascii=False, indent=2))
