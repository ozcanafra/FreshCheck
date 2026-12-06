"""FreshCheck API testleri.  Çalıştırma:  pytest -v

Gerçek bir meyve fotoğrafı olmadığından Pillow ile düz renkli bir görsel üretiyoruz.
Model bunda kararsız kalır ("emin": false) — bu normal; amaç uçtan uca akışı doğrulamak.
"""
import io
import json
import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from PIL import Image

KOK = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(KOK))

from app.main import app  # noqa: E402

TEST_GORSEL = Path(__file__).parent / "ornek_duz_renk.jpg"
SINIF_SAYISI = 12


def ornek_gorsel() -> bytes:
    """Düz renkli (elma kırmızısı) 640×480 JPEG üretir, tests/ içine de kaydeder."""
    if not TEST_GORSEL.exists():
        Image.new("RGB", (640, 480), (200, 50, 40)).save(TEST_GORSEL, "JPEG", quality=90)
    return TEST_GORSEL.read_bytes()


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:  # "with" → lifespan çalışır, model yüklenir
        yield c


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200
    h = r.json()
    # Sözleşmedeki alanlar (varsayılan model)
    assert h["status"] == "ok" and h["model_yuklu"] is True and h["model"] == "EfficientNet-B0"
    # Model seçici için: iki model de yüklü
    assert h["varsayilan"] == "efficientnetb0"
    assert h["modeller"] == [
        {"id": "efficientnetb0", "ad": "EfficientNet-B0", "yuklu": True, "test_dogrulugu": 0.9867},
        {"id": "resnet18", "ad": "ResNet-18", "yuklu": True, "test_dogrulugu": 0.9878},
    ]


def test_test_dogrulugu_configten_gelir(client):
    """Arayüzdeki doğruluk satırı koda gömülü değil: config.json'daki test_accuracy'den gelir."""
    cfg = json.loads((KOK / "freshcheck_model_paketi" / "config.json").read_text(encoding="utf-8"))
    h = client.get("/health").json()
    assert {m["id"]: m["test_dogrulugu"] for m in h["modeller"]} == cfg["test_accuracy"]


def test_predict_ornek_gorsel(client):
    r = client.post("/predict", files={"file": ("ornek.jpg", ornek_gorsel(), "image/jpeg")})
    assert r.status_code == 200
    v = r.json()
    assert set(v) == {"sinif", "meyve", "durum", "taze_mi", "guven", "emin", "tum_olasiliklar", "sure_ms"}
    assert len(v["tum_olasiliklar"]) == SINIF_SAYISI
    assert abs(sum(v["tum_olasiliklar"].values()) - 1) < 1e-2
    assert v["guven"] == max(v["tum_olasiliklar"].values())
    assert v["durum"] in ("Taze", "Çürük")
    assert v["taze_mi"] == v["sinif"].startswith("taze_")
    assert v["emin"] == (v["guven"] >= 0.9)  # config.json'daki yeni eşik


@pytest.mark.parametrize("model", ["efficientnetb0", "resnet18"])
def test_predict_model_secimi(client, model):
    """Her iki model de seçilerek kullanılabilmeli."""
    r = client.post("/predict", files={"file": ("ornek.jpg", ornek_gorsel(), "image/jpeg")},
                    data={"model": model})
    assert r.status_code == 200
    assert len(r.json()["tum_olasiliklar"]) == SINIF_SAYISI


def test_iki_model_farkli_cikti_verir(client):
    """Seçim gerçekten farklı modele gidiyor mu? Aynı görselde olasılıklar farklı olmalı."""
    sonuc = {}
    for model in ("efficientnetb0", "resnet18"):
        r = client.post("/predict", files={"file": ("ornek.jpg", ornek_gorsel(), "image/jpeg")},
                        data={"model": model})
        sonuc[model] = r.json()["tum_olasiliklar"]
    assert sonuc["efficientnetb0"] != sonuc["resnet18"]


def test_model_alani_yoksa_varsayilan(client):
    """model alanı gönderilmezse config.json'daki varsayılan model (EfficientNet-B0) kullanılır."""
    gorsel = ornek_gorsel()
    varsayilan = client.post("/predict", files={"file": ("o.jpg", gorsel, "image/jpeg")}).json()
    effnet = client.post("/predict", files={"file": ("o.jpg", gorsel, "image/jpeg")},
                         data={"model": "efficientnetb0"}).json()
    assert varsayilan["tum_olasiliklar"] == effnet["tum_olasiliklar"]


def test_bilinmeyen_model(client):
    r = client.post("/predict", files={"file": ("ornek.jpg", ornek_gorsel(), "image/jpeg")},
                    data={"model": "vgg16"})
    assert r.status_code == 400
    assert r.json()["hata"].startswith("Bilinmeyen model.")


def test_predict_png_seffaf(client):
    """RGBA (şeffaf) PNG de kabul edilmeli."""
    buf = io.BytesIO()
    Image.new("RGBA", (300, 300), (255, 200, 0, 128)).save(buf, "PNG")
    r = client.post("/predict", files={"file": ("x.png", buf.getvalue(), "image/png")})
    assert r.status_code == 200


def test_predict_resim_degil(client):
    r = client.post("/predict", files={"file": ("not.txt", b"bu bir metin dosyasi", "text/plain")})
    assert r.status_code == 400
    assert r.json() == {"hata": "Bu dosya bir fotoğraf değil."}


def test_predict_dosya_yok(client):
    r = client.post("/predict")
    assert r.status_code == 400
    assert "hata" in r.json()


def test_predict_cok_buyuk(client):
    r = client.post("/predict", files={"file": ("big.jpg", b"\0" * (10 * 1024 * 1024 + 1), "image/jpeg")})
    assert r.status_code == 413
    assert r.json() == {"hata": "Fotoğraf çok büyük (en fazla 10 MB)."}


def test_arayuz_servis_ediliyor(client):
    r = client.get("/")
    assert r.status_code == 200
    assert "FreshCheck" in r.text


def test_sadece_biri_eksikse_digeri_calisir(tmp_path, monkeypatch):
    """ResNet-18 dosyası yoksa EfficientNet-B0 çalışmaya devam etmeli, ResNet-18 isteği 503 almalı."""
    import shutil
    paket = KOK / "freshcheck_model_paketi"
    (tmp_path / "models").mkdir()
    shutil.copy(paket / "models" / "efficientnetb0.onnx", tmp_path / "models")
    cfg = json.loads((paket / "config.json").read_text(encoding="utf-8"))
    cfg["model_path"] = str(tmp_path / "models" / "efficientnetb0.onnx")
    (tmp_path / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
    monkeypatch.setenv("FRESHCHECK_CONFIG", str(tmp_path / "config.json"))

    with TestClient(app) as c:
        h = c.get("/health").json()
        assert h["model_yuklu"] is True
        assert {m["id"]: m["yuklu"] for m in h["modeller"]} == {"efficientnetb0": True, "resnet18": False}
        dosya = {"file": ("o.jpg", ornek_gorsel(), "image/jpeg")}
        assert c.post("/predict", files=dosya, data={"model": "efficientnetb0"}).status_code == 200
        r = c.post("/predict", files=dosya, data={"model": "resnet18"})
        assert r.status_code == 503 and r.json() == {"hata": "Model şu an kullanılamıyor."}


def test_model_yoksa_cokmez(tmp_path, monkeypatch):
    """Model dosyası bulunamazsa sunucu açılmalı, /health false, /predict 503 dönmeli."""
    cfg = json.loads((KOK / "freshcheck_model_paketi" / "config.json").read_text(encoding="utf-8"))
    cfg["model_path"] = str(tmp_path / "olmayan_model.onnx")
    bozuk = tmp_path / "config.json"
    bozuk.write_text(json.dumps(cfg), encoding="utf-8")
    monkeypatch.setenv("FRESHCHECK_CONFIG", str(bozuk))

    with TestClient(app) as c:
        h = c.get("/health").json()
        assert h["status"] == "ok" and h["model_yuklu"] is False
        assert not any(m["yuklu"] for m in h["modeller"])
        r = c.post("/predict", files={"file": ("ornek.jpg", ornek_gorsel(), "image/jpeg")})
        assert r.status_code == 503
        assert r.json() == {"hata": "Model şu an kullanılamıyor."}
