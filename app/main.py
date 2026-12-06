"""FreshCheck — FastAPI sunucusu.

Uç noktalar:
    GET  /health   -> sunucu ve model durumu
    POST /predict  -> fotoğraftan meyve türü + tazelik tahmini
    GET  /         -> tek sayfalık arayüz (static/ klasörü)

İki model de (EfficientNet-B0 ve ResNet-18) uygulama açılırken (lifespan) BİR KEZ
yüklenir; kullanıcı arayüzden hangisiyle tahmin yapılacağını seçer. Bir model
yüklenemezse sunucu yine açılır; o model "yuklu": false görünür ve onunla yapılan
/predict istekleri 503 alır. Sahte tahmin üretilmez.
"""
import io
import json
import logging
import os
import tempfile
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, File, Form, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image, UnidentifiedImageError

# Hazır model paketi: ön işleme ve çıkarım mantığı orada, burada sadece kullanıyoruz.
from freshcheck_model_paketi.predict import BASE_DIR as PAKET_DIR, FreshCheckModel

KOK_DIR = Path(__file__).resolve().parent.parent
STATIC_DIR = KOK_DIR / "static"

VARSAYILAN_CONFIG = PAKET_DIR / "config.json"

MAKS_BOYUT = 10 * 1024 * 1024  # 10 MB

# Desteklenen modeller: kimlik (= models/ klasöründeki dosya adı) -> görünen isim
MODEL_ADLARI = {"efficientnetb0": "EfficientNet-B0", "resnet18": "ResNet-18"}

HATA_RESIM_DEGIL = "Bu dosya bir fotoğraf değil."
HATA_COK_BUYUK = "Fotoğraf çok büyük (en fazla 10 MB)."
HATA_MODEL_YOK = "Model şu an kullanılamıyor."
HATA_BILINMEYEN_MODEL = "Bilinmeyen model. Seçenekler: " + ", ".join(MODEL_ADLARI)

# uvicorn'un kendi logger'ı: mesajlar terminalde sunucu loglarıyla birlikte görünür
log = logging.getLogger("uvicorn.error")


def modelleri_yukle(config_path: Path) -> tuple[str, dict, dict]:
    """Varsayılan model kimliğini, {kimlik: FreshCheckModel | None} sözlüğünü ve
    config.json'daki {kimlik: test doğruluğu} sözlüğünü döndürür.

    Varsayılan model, config.json'daki model_path'tir. Diğer model için config'in bir
    KOPYASI geçici bir dosyaya yazılır (sadece model_path farklı) ve aynı FreshCheckModel
    sınıfına verilir. Böylece paketteki config.json ve predict.py hiç değişmez; iki model
    de birebir aynı ön işlemeyi kullanır.
    """
    modeller = {k: None for k in MODEL_ADLARI}
    try:
        cfg = json.loads(config_path.read_text(encoding="utf-8"))
    except Exception as e:
        log.error("config.json okunamadı: %s", e)
        return "efficientnetb0", modeller, {}

    # Model başına test doğruluğu (ör. {"efficientnetb0": 0.9867}); yoksa boş
    dogruluk = cfg.get("test_accuracy") or {}

    varsayilan_yol = Path(cfg["model_path"])
    if not varsayilan_yol.is_absolute():
        varsayilan_yol = PAKET_DIR / varsayilan_yol
    varsayilan = varsayilan_yol.stem
    modeller.setdefault(varsayilan, None)  # listede olmayan bir dosya adı da olabilir

    for kimlik in modeller:
        try:
            if kimlik == varsayilan:
                modeller[kimlik] = FreshCheckModel(config_path)
            else:
                kopya = dict(cfg, model_path=str(varsayilan_yol.parent / f"{kimlik}.onnx"))
                with tempfile.TemporaryDirectory() as d:  # config yalnızca __init__'te okunur
                    gecici = Path(d) / "config.json"
                    gecici.write_text(json.dumps(kopya, ensure_ascii=False), encoding="utf-8")
                    modeller[kimlik] = FreshCheckModel(gecici)
            log.info("Model yüklendi: %s", MODEL_ADLARI.get(kimlik, kimlik))
        except Exception as e:  # dosya yok, bozuk ONNX...
            log.error("Model yüklenemedi (%s): %s", kimlik, e)
    return varsayilan, modeller, dogruluk


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Uygulama açılışı: modelleri bir kez yükle; hata olursa çökme, durumu kaydet."""
    # Hangi config.json? Varsayılan: paketin kendi config'i. FRESHCHECK_CONFIG ortam
    # değişkeniyle değiştirilebilir (testlerde "model yok" senaryosu için kullanılıyor).
    config_path = Path(os.environ.get("FRESHCHECK_CONFIG", VARSAYILAN_CONFIG))
    app.state.varsayilan, app.state.modeller, app.state.dogruluk = modelleri_yukle(config_path)
    yield
    app.state.modeller = {}


app = FastAPI(title="FreshCheck", lifespan=lifespan)


def hata(kod: int, mesaj: str) -> JSONResponse:
    """Tüm hatalar aynı biçimde: {"hata": "..."}"""
    return JSONResponse(status_code=kod, content={"hata": mesaj})


def model_adi(kimlik: str) -> str:
    return MODEL_ADLARI.get(kimlik, kimlik)


@app.get("/health")
def health():
    modeller = app.state.modeller
    return {
        "status": "ok",
        # Sözleşmedeki alanlar varsayılan modeli anlatır
        "model_yuklu": modeller.get(app.state.varsayilan) is not None,
        "model": model_adi(app.state.varsayilan),
        # Arayüzdeki model seçici için: tüm modeller ve yüklenip yüklenmedikleri
        "varsayilan": app.state.varsayilan,
        "modeller": [
            {
                "id": k,
                "ad": model_adi(k),
                "yuklu": m is not None,
                "test_dogrulugu": app.state.dogruluk.get(k),  # config.json'dan; yoksa null
            }
            for k, m in modeller.items()
        ],
    }


@app.post("/predict")
async def predict(file: UploadFile | None = File(None), model: str | None = Form(None)):
    # "model" alanı isteğe bağlı: gönderilmezse varsayılan model (config.json) kullanılır
    kimlik = model or app.state.varsayilan
    if kimlik not in app.state.modeller:
        return hata(400, HATA_BILINMEYEN_MODEL)
    secili = app.state.modeller[kimlik]
    if secili is None:
        return hata(503, HATA_MODEL_YOK)
    if file is None:
        return hata(400, HATA_RESIM_DEGIL)

    # 10 MB + 1 bayt oku: sınırı aşıp aşmadığını tüm dosyayı belleğe almadan anlarız.
    veri = await file.read(MAKS_BOYUT + 1)
    if len(veri) > MAKS_BOYUT:
        return hata(413, HATA_COK_BUYUK)

    # Gerçekten açılabilen bir resim mi? (uzantıya / content-type'a güvenmiyoruz)
    try:
        img = Image.open(io.BytesIO(veri))
        img.load()
    except (UnidentifiedImageError, OSError, ValueError, Image.DecompressionBombError):
        return hata(400, HATA_RESIM_DEGIL)

    # Çıkarım CPU'da çalışır; olay döngüsünü kilitlememek için ayrı iş parçacığında.
    try:
        sonuc = await run_in_threadpool(secili.predict, img)
    except Exception as e:  # açılıp da RGB'ye çevrilemeyen tuhaf formatlar vb.
        log.warning("Tahmin başarısız: %s", e)
        return hata(400, HATA_RESIM_DEGIL)
    return sonuc  # predict() çıktısı aynen


# Arayüz: static/ klasörü kök adreste. API rotalarından SONRA bağlanmalı.
app.mount("/", StaticFiles(directory=STATIC_DIR, html=True), name="static")
