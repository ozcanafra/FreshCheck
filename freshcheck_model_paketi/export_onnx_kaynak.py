"""best_model.pth -> freshcheck_<model>.onnx + config.json, PyTorch ile çıktı eşitliği doğrulaması."""
import json, sys
from pathlib import Path
import numpy as np, torch, torch.nn as nn, onnxruntime as ort
from torchvision.models import efficientnet_b0, resnet18

src_root, out_root = Path(sys.argv[1]), Path(sys.argv[2])
out_root.mkdir(parents=True, exist_ok=True)

def build(name, n):
    if name == "EfficientNet-B0":
        m = efficientnet_b0(weights=None); m.classifier[1] = nn.Linear(m.classifier[1].in_features, n)
    else:
        m = resnet18(weights=None); m.fc = nn.Linear(m.fc.in_features, n)
    return m

for name in ("EfficientNet-B0", "ResNet-18"):
    ckpt = torch.load(src_root / name / "outputs/checkpoints/best_model.pth", map_location="cpu", weights_only=True)
    classes = ckpt["class_names"]
    m = build(name, len(classes)); m.load_state_dict(ckpt["model_state"]); m.eval()
    slug = name.lower().replace("-", "")
    onnx_path = out_root / f"{slug}.onnx"
    torch.onnx.export(m, torch.randn(1, 3, 224, 224), str(onnx_path), input_names=["input"],
                      output_names=["logits"], dynamic_axes={"input": {0: "batch"}, "logits": {0: "batch"}},
                      opset_version=17, dynamo=False)
    x = torch.randn(4, 3, 224, 224)
    with torch.no_grad(): ref = m(x).numpy()
    got = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"]).run(None, {"input": x.numpy()})[0]
    print(name, "epoch", ckpt["epoch"], "val_f1", round(ckpt["val_macro_f1"], 4),
          "max|diff|", float(np.abs(ref - got).max()), "size MB", round(onnx_path.stat().st_size / 1e6, 1))
    print("  classes:", classes)

json.dump({
    "model_path": "models/efficientnetb0.onnx",
    "class_names": classes,
    "resize_short_side": 256, "input_size": [224, 224],
    "mean": [0.485, 0.456, 0.406], "std": [0.229, 0.224, 0.225],
    "channel_order": "NCHW", "apply_softmax": True, "confidence_threshold": 0.6,
    "meyve_tr": {"cilek": "Çilek", "elma": "Elma", "muz": "Muz", "nar": "Nar", "portakal": "Portakal", "uzum": "Üzüm"},
    "durum_tr": {"taze": "Taze", "curuk": "Çürük"}
}, open(out_root / "config.json", "w", encoding="utf-8"), ensure_ascii=False, indent=2)
