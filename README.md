---
title: FreshCheck
emoji: 🍎
colorFrom: green
colorTo: yellow
sdk: docker
app_port: 7860
pinned: false
short_description: Meyve tazelik sınıflandırma
---

# FreshCheck — Meyven taze mi?

**Meyve Görüntülerinden Taze ve Bozulmuş Ürünlerin Sınıflandırılması**
Fırat Üniversitesi · Bilgisayar Mühendisliği Tasarım dersi projesi

Kullanıcı telefonla meyve fotoğrafı çeker ya da yükler; uygulama meyvenin türünü
(çilek, elma, muz, nar, portakal, üzüm) ve **taze mi çürük mü** olduğunu güven
yüzdesiyle gösterir. İki model vardır: 12 sınıflı **EfficientNet-B0** (varsayılan) ve
**ResNet-18**, ikisi de ONNX'e aktarılmıştır; sunucuda PyTorch gerekmez. Kullanıcı ana
sayfadan hangi modelle tahmin yapılacağını seçer, sonuç ekranında da aynı fotoğrafı
diğer modelle deneyip iki modeli karşılaştırabilir.

## Mimari

```
Telefon / tarayıcı                         Sunucu (FastAPI + uvicorn)
┌──────────────────────┐   POST /predict   ┌──────────────────────────────────┐
│ static/ (HTML+CSS+JS)│ ───────────────▶  │ app/main.py                      │
│ • fotoğraf çek/seç   │   multipart       │  • boyut / format kontrolü       │
│ • canvas ile ≤1024px │                   │  • FreshCheckModel.predict()     │
│ • sonuç ekranı       │ ◀───────────────  │    (freshcheck_model_paketi/)    │
└──────────────────────┘      JSON         │  • onnxruntime (CPU)             │
                                           └──────────────────────────────────┘
```

| Klasör / dosya | Görevi |
|---|---|
| `freshcheck_model_paketi/` | Hazır model paketi: ONNX modelleri, `config.json`, `predict.py` (ön işleme + çıkarım). **Değiştirilmez**, uygulama sadece import eder. |
| `app/main.py` | FastAPI: `/predict`, `/health`, statik arayüz. İki model de açılışta bir kez yüklenir. |
| `static/` | Tek sayfalık arayüz (saf HTML + CSS + vanilla JS). |
| `tests/test_api.py` | API testleri (pytest). |
| `Dockerfile` | Hugging Face Spaces (Docker SDK, port 7860) imajı. |

## Yerelde çalıştırma

Python 3.10+ gerekir.

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate    ·   macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt

uvicorn app.main:app --reload
```

Tarayıcıda <http://127.0.0.1:8000> adresini aç. Sağlık kontrolü:

```bash
curl http://127.0.0.1:8000/health
# {"status":"ok","model_yuklu":true,"model":"EfficientNet-B0"}
```

### Testler

```bash
pip install -r requirements-dev.txt
pytest -v
```

## API

### `GET /health`
```json
{
  "status": "ok", "model_yuklu": true, "model": "EfficientNet-B0",
  "varsayilan": "efficientnetb0",
  "modeller": [
    {"id": "efficientnetb0", "ad": "EfficientNet-B0", "yuklu": true, "test_dogrulugu": 0.9867},
    {"id": "resnet18", "ad": "ResNet-18", "yuklu": true, "test_dogrulugu": 0.9878}
  ]
}
```
`model_yuklu` ve `model` varsayılan modeli anlatır; `modeller` listesi arayüzdeki model
seçicisini besler. `test_dogrulugu`, `config.json`'daki `test_accuracy` alanından gelir
ve ana sayfanın altındaki "Test doğruluğu %98,7 · 12 sınıf" satırında gösterilir.

### `POST /predict`
`multipart/form-data`:

| Alan | Zorunlu | Açıklama |
|---|---|---|
| `file` | evet | Fotoğraf |
| `model` | hayır | `efficientnetb0` veya `resnet18`. Gönderilmezse varsayılan model kullanılır. |

```bash
curl -F "file=@elma.jpg" http://127.0.0.1:8000/predict                    # varsayılan
curl -F "file=@elma.jpg" -F "model=resnet18" http://127.0.0.1:8000/predict  # ResNet-18
```

Başarılı yanıt (`predict()` çıktısı aynen):
```json
{
  "sinif": "taze_elma", "meyve": "Elma", "durum": "Taze", "taze_mi": true,
  "guven": 0.961, "emin": true,
  "tum_olasiliklar": {"curuk_cilek": 0.0012, "...": "...", "taze_uzum": 0.0004},
  "sure_ms": 13.2
}
```

`emin`, en yüksek olasılığın `config.json`'daki `confidence_threshold` (**0,9**) değerine
eşit ya da büyük olup olmadığını gösterir. Arayüz `emin: false` ise taze/çürük sonucu
yerine **"Emin değilim"** gösterir.

Hatalar her zaman `{"hata": "..."}` biçimindedir:

| Kod | Durum | Mesaj |
|---|---|---|
| 400 | Dosya resim değil / açılamıyor | Bu dosya bir fotoğraf değil. |
| 400 | `model` alanı tanınmıyor | Bilinmeyen model. Seçenekler: efficientnetb0, resnet18 |
| 413 | Dosya 10 MB'tan büyük | Fotoğraf çok büyük (en fazla 10 MB). |
| 503 | Seçilen model yüklenemedi | Model şu an kullanılamıyor. |

Bir model dosyası yoksa ya da bozuksa sunucu **çökmez**: açılır, o model `/health`'te
`"yuklu": false` görünür ve arayüzde seçeneği üstü çizili, seçilemez olur. Hiçbir model
yüklenemezse arayüzün üstünde kırmızı "Model yüklenemedi" bandı görünür. Sahte tahmin
üretilmez.

## Telefondan test

**Aynı Wi-Fi ağında (galeriden seçme için yeterli):**

```bash
uvicorn app.main:app --host 0.0.0.0 --port 8000
```

Bilgisayarın yerel IP'sini bul (Windows: `ipconfig`, macOS/Linux: `ip a` / `ifconfig`)
ve telefonda `http://192.168.x.x:8000` adresini aç. Windows Güvenlik Duvarı izin
isteyebilir.

**Kamerayla doğrudan çekim için HTTPS gerekir.** Tarayıcılar kamera erişimini yalnızca
güvenli bağlantıda (HTTPS veya localhost) verir. En kolay yol [ngrok](https://ngrok.com):

```bash
uvicorn app.main:app --port 8000
ngrok http 8000
```

ngrok'un verdiği `https://....ngrok-free.app` adresini telefonda aç.
(Not: `<input capture>` çoğu telefonda HTTP üzerinde de kamera uygulamasını açar;
yine de demo için HTTPS en güvenilir yoldur. Hugging Face Spaces zaten HTTPS'tir.)

### Yedek demo betiği (Windows): `demo.ps1`

Space çalışmazsa demo bilgisayardan yapılır. Bir kerelik kurulum:

```powershell
winget install --id Ngrok.Ngrok -e --source winget
ngrok config add-authtoken <TOKEN>   # https://dashboard.ngrok.com/get-started/your-authtoken
```

Demo günü tek komut:

```powershell
powershell -ExecutionPolicy Bypass -File .\demo.ps1
```

Betik uygulamayı başlatır, `/health` ile iki modelin yüklendiğini gösterir, ngrok
tünelini açar ve HTTPS adresini ekrana yazıp panoya kopyalar. Ctrl+C ikisini birlikte
kapatır. Günlükler `%TEMP%\freshcheck-demo\` klasöründedir. Ücretsiz ngrok, sitenin ilk
açılışında bir uyarı sayfası gösterir; "Visit Site" düğmesine basmak yeterlidir.
Demo boyunca bilgisayar açık, uykuya geçmeyecek şekilde ve internete bağlı kalmalıdır.

## Model seçimi (EfficientNet-B0 / ResNet-18)

İki model de sunucu açılırken yüklenir; kullanıcı ana sayfadaki **Model** seçicisinden
istediğini seçer. Seçim tarayıcıda hatırlanır. Sonuç ekranındaki **"Aynı fotoğrafı …
ile dene"** butonu, fotoğrafı yeniden çekmeden diğer modele gönderir; demoda iki modeli
yan yana karşılaştırmak için kullanılabilir. Detaylar kartında hangi modelin
kullanıldığı ve süresi yazar.

Ön işleme iki modelde de birebir aynıdır: ikinci model, paketteki `config.json`'ın
yalnızca `model_path`'i değiştirilmiş geçici bir kopyasıyla aynı `FreshCheckModel`
sınıfından yüklenir. Paketteki dosyalar değişmez.

**Varsayılan modeli değiştirmek** (seçim yapılmamışsa ve `model` alanı gönderilmezse
kullanılan) için `freshcheck_model_paketi/config.json` içinde:

```json
"model_path": "models/resnet18.onnx",
```

Yeni bir model eklemek için `.onnx` dosyasını `models/` klasörüne koyup `app/main.py`
içindeki `MODEL_ADLARI` ile `static/app.js` içindeki `MODELLER` sözlüğüne ve
`static/index.html`'deki seçiciye ekle.

## Hugging Face Spaces'e deploy

1. <https://huggingface.co/new-space> → **SDK: Docker** → *Blank* şablonu seç.
2. Bu README'nin en üstündeki YAML bloğu (`sdk: docker`, `app_port: 7860`) Space
   ayarlarını tanımlar; silme.
3. Git LFS'i kur ve depoyu gönder:

```bash
git lfs install
git init
git remote add space https://huggingface.co/spaces/<kullanici>/<space-adi>
git add .
git commit -m "FreshCheck ilk sürüm"
git push space main
```

Space, `Dockerfile`'ı derleyip uygulamayı 7860 portunda (kullanıcı 1000 ile) çalıştırır.
Derleme loglarını Space sayfasındaki **Logs** sekmesinden izleyebilirsin.

Docker'ı yerelde denemek için:

```bash
docker build -t freshcheck .
docker run -p 7860:7860 freshcheck
# → http://127.0.0.1:7860
```

### Git LFS

ONNX modelleri büyüktür (EfficientNet-B0 ≈ 16 MB, ResNet-18 ≈ 45 MB). Hugging Face,
10 MB üzerindeki ve ikili dosyaları LFS dışında kabul etmez. `.gitattributes` bunu
otomatik ayarlar:

```
*.onnx filter=lfs diff=lfs merge=lfs -text
```

`git lfs ls-files` komutuyla modellerin LFS'te olduğunu doğrulayabilirsin. Git LFS'i
`git add`'den **önce** kurmayı unutma; aksi hâlde dosyalar normal git nesnesi olarak
eklenir (`git rm --cached` ile çıkarıp tekrar ekle).

## Render'a deploy (ücretsiz, bilgisayar kapalıyken de açık)

Repo GitHub'da olmalı. Kökteki `render.yaml` ayarları hazır tutar (Docker, ücretsiz plan,
Frankfurt, sağlık kontrolü `/health`).

1. https://render.com → **GitHub ile giriş**.
2. **New → Blueprint** → repoyu seç → **Apply**.
3. Derleme bitince adres `https://freshcheck-xxxx.onrender.com` biçimindedir.

Notlar:
- Konteyner portu Render'ın verdiği `PORT` değişkeninden okur, yoksa 7860 kullanır;
  aynı Dockerfile HF Spaces'te de çalışır.
- Ücretsiz plan 15 dakika trafik gelmezse uyur; ilk istek yaklaşık 1 dakika sürer.
  **Demodan 2–3 dakika önce siteyi bir kez açın.**
- `web` dalına her push otomatik yeniden deploy eder (`render.yaml` içindeki `branch`).

## Arayüz akışı

1. **Ana sayfa** — "Fotoğraf çek" kamerayı (`capture="environment"`), "Galeriden seç"
   galeriyi açar. Masaüstünde kesik çizgili alana fotoğraf sürüklenebilir.
2. **Analiz ediliyor** — Fotoğraf tarayıcıda uzun kenarı en fazla 1024 px olacak şekilde
   küçültülür (JPEG, 0,9 kalite) ve gönderilir. Adımlar gerçek duruma göre ilerler:
   fotoğraf okundu → sunucuya ulaştı → yanıt bekleniyor. "İptal et" isteği
   `AbortController` ile keser.
3. **Sonuç** — Taze (✓ yeşil), Çürük (✕ kırmızı) ya da Emin değilim (! amber). Sonuç
   hiçbir zaman yalnızca renkle verilmez; rozet her zaman simge + metin içerir.
   "Detaylar" kartında en olası 3 sınıf, "Tümünü göster" ile 12 sınıfın tamamı görünür.

## Varsayımlar

Belirsiz kalan noktalarda yapılan tercihler:

1. **Hata kontrol sırası:** `/predict` önce modelin yüklü olup olmadığına (503), sonra
   boyuta (413), en son dosyanın resim olup olmadığına (400) bakar. Model yokken dosyayı
   okumaya gerek yok.
2. **`file` alanı hiç gönderilmezse** FastAPI'nin varsayılan 422 hatası yerine 400
   "Bu dosya bir fotoğraf değil." döner (tüm hatalar `{"hata": ...}` biçiminde kalsın diye).
3. **Model adı** (`/health` → `"model"`), `config.json`'daki `model_path` dosya adından
   türetilir (`efficientnetb0` → "EfficientNet-B0", `resnet18` → "ResNet-18").
4. **Analiz adımlarının anlamı:** tarayıcıda `fetch` yükleme ilerlemesi veremediği için
   istek `XMLHttpRequest` ile gönderiliyor; iptal yine `AbortController` sinyaliyle
   (`signal` → `xhr.abort()`) yapılıyor. 1. adım fotoğraf tarayıcıda okunup küçültülünce,
   2. adım yükleme bitip istek sunucuya ulaşınca, 3. adım yanıt gelince tamamlanır.
   Sunucu içindeki 224 × 224 ön işleme ile çıkarım tek bir istekte yapıldığından ayrı
   ayrı izlenmez.
5. **Analiz ekranı en az 0,7 sn görünür.** Yerel ağda yanıt ~20 ms'de geldiği için ekran
   aksi hâlde göz açıp kapayana kadar kaybolur. Bu yalnızca geçişi geciktirir; sonuç
   gerçek model çıktısıdır.
6. **Çürük açıklama cümlesi:** Tasarım görselinde "Bu çilekte bozulma belirtileri var"
   yazıyor; tüm meyvelerde ek uyumu sorunsuz olduğu için yazılı tarifteki
   "Bu {meyve} bozulma belirtileri gösteriyor. Tüketmemeni öneririz." kullanıldı.
7. **"Emin değilim" metnindeki %90** sabit yazıldı (tarifteki metin). Eşik
   `config.json`'da değiştirilirse `static/app.js` içindeki metin de güncellenmeli.
8. **"Tümünü göster"** bir sayfaya gitmediği, sadece listeyi açtığı için bağlantı gibi
   görünen bir `<button>` olarak yapıldı (erişilebilirlik: `aria-expanded`).
9. **Kesik çizgili kadraj alanına dokunmak** da kamerayı açar (masaüstünde dosya seçici).
10. **Tarayıcı fotoğrafı çözemezse** (ör. bazı tarayıcılarda HEIC) küçültme atlanır ve
    orijinal dosya gönderilir; sunucu açamazsa 400 hatası gösterilir.
11. **Telefonun geri tuşu** uygulama içinde ana sayfaya döner (history API); analiz
    sırasında basılırsa istek iptal edilir.
12. **Test görseli:** Gerçek meyve fotoğrafı olmadığından `tests/ornek_duz_renk.jpg`
    Pillow ile üretilen düz renkli bir görseldir; model bunda doğal olarak kararsızdır
    (`"emin": false`).
13. **Test doğruluğu** koda gömülü değil; `config.json`'da model başına tutulur:
    `"test_accuracy": {"efficientnetb0": 0.9867, "resnet18": 0.9878}` (900 test
    görüntüsü; ResNet-18'de 11 hata). Arayüz bunu `/health` üzerinden alır ve seçili
    modele göre tek ondalıkla gösterir (%98,7 / %98,8). Bir modelin değeri yoksa satırda
    yalnızca "12 sınıf" yazar. `predict.py` bu alanı okumaz; tahmin davranışı değişmez.
    Bu, `confidence_threshold` dışında `config.json`'a yapılan ikinci değişikliktir.
14. Geliştirme bağımlılıkları (`pytest`, `httpx`) Docker imajını küçük tutmak için ayrı
    `requirements-dev.txt` dosyasında.
15. **Model seçimi için `/health` ve `/predict` genişletildi** (geriye uyumlu):
    `/health`'e `varsayilan` ve `modeller` alanları, `/predict`'e isteğe bağlı `model`
    alanı eklendi. `/predict` yanıtı değişmedi; hangi modelin kullanıldığını arayüz
    kendisi biliyor.
16. **İki model birlikte** ~60 MB disk ve ~210 MB bellek kullanır (Docker konteynerinde ölçüldü); HF Spaces'in ücretsiz
    CPU katmanı için sorun değil.
