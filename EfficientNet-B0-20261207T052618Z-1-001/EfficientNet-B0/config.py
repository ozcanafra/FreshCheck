"""Proje genelindeki yollar ve hiperparametreler tek yerde (EfficientNet-B0)."""
from pathlib import Path

# ---------------------------------------------------------------- Model
MODEL_NAME = "EfficientNet-B0"
BACKBONE_LABEL = "features[6–8]"   # grafik/log etiketi
HEAD_LABEL = "classifier"

# ---------------------------------------------------------------- Yollar
ROOT_DIR = Path(__file__).resolve().parent          # .../tasarim/EfficientNet-B0
PROJECT_DIR = ROOT_DIR.parent                       # .../tasarim
RAW_DATA_DIR = PROJECT_DIR / "data"                 # orijinal görseller
DATA_DIR = PROJECT_DIR / "data_256"                 # kısa kenarı 256 px'e küçültülmüş kopya
SPLITS = ("train", "val", "test")

OUTPUT_DIR = ROOT_DIR / "outputs"
CHECKPOINT_DIR = OUTPUT_DIR / "checkpoints"
FIGURE_DIR = OUTPUT_DIR / "figures"
RESULTS_DIR = OUTPUT_DIR / "results"
BEST_MODEL_PATH = CHECKPOINT_DIR / "best_model.pth"
LAST_MODEL_PATH = CHECKPOINT_DIR / "last_model.pth"
HISTORY_PATH = OUTPUT_DIR / "history.csv"

# ---------------------------------------------------------------- Görsel
RESIZE_SHORT_SIDE = 256     # ön işleme + Resize
IMG_SIZE = 224              # modele giren kırpma boyutu
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

# ---------------------------------------------------------------- Veri artırma (yalnızca train)
# Çürük/taze ayrımı renk ve doku ipuçlarına dayandığı için ılımlı tutuldu.
# Hue ve saturation BİLİNÇLİ OLARAK kullanılmıyor (kahverengileşme = çürüklük sinyali).
AUG_HFLIP_P = 0.5
AUG_ROTATION_DEG = 15
AUG_BRIGHTNESS = 0.15
AUG_CONTRAST = 0.15

# ---------------------------------------------------------------- Eğitim
SEED = 42
EPOCHS = 50
BATCH_SIZE = 64
NUM_WORKERS = 4
LR_BACKBONE = 1e-4          # features[6-8]  (ResNet-18'deki layer4 karşılığı)
LR_HEAD = 1e-3              # classifier     (ResNet-18'deki fc karşılığı)
WEIGHT_DECAY = 1e-4
MIN_LR = 1e-6               # cosine sonunda inilecek en düşük lr
USE_AMP = True              # karışık hassasiyet (RTX 4060 için hız + bellek)

# En iyi model ölçütü: val Macro-F1 (eşitlikte daha düşük val loss)


def as_dict() -> dict:
    """Checkpoint'e kaydedilecek hiperparametreler."""
    keys = [
        "MODEL_NAME", "RESIZE_SHORT_SIDE", "IMG_SIZE", "AUG_HFLIP_P", "AUG_ROTATION_DEG",
        "AUG_BRIGHTNESS", "AUG_CONTRAST", "SEED", "EPOCHS", "BATCH_SIZE",
        "LR_BACKBONE", "LR_HEAD", "WEIGHT_DECAY", "MIN_LR", "USE_AMP",
    ]
    return {k: globals()[k] for k in keys}
