/* FreshCheck — arayüz mantığı (vanilla JS, framework yok)
 *
 * Akış:  Ana sayfa  →  Analiz ediliyor  →  Sonuç (taze / çürük / emin değilim / hata)
 * Ekranlar arası geçiş sayfa yenilenmeden yapılır; telefonun "geri" tuşu da çalışsın
 * diye history API kullanılır.
 */
"use strict";

// ---------- Sabitler ----------
const MAKS_KENAR = 1024;      // göndermeden önce uzun kenar en fazla 1024 px
const JPEG_KALITE = 0.9;
const MIN_ANALIZ_MS = 700;    // analiz ekranı göz açıp kapayana kadar kaybolmasın

const DURUM_TR = { taze: "Taze", curuk: "Çürük" };
const MEYVE_TR = { cilek: "çilek", elma: "elma", muz: "muz", nar: "nar", portakal: "portakal", uzum: "üzüm" };

// Durum → renk, simge ve rozet metni (sonuç asla sadece renkle verilmez: simge + metin)
const DURUMLAR = {
  taze:  { cls: "is-fresh",  bar: "#639922", icon: "i-check",  label: "Taze" },
  curuk: { cls: "is-rotten", bar: "#E24B4A", icon: "i-x",      label: "Çürük" },
  emin_degil: { cls: "is-unsure", bar: "#EF9F27", icon: "i-unsure", label: "Emin değilim" },
};
const DIGER_BAR = "#888780";

// Modeller: kimlik → görünen ad. Test doğruluğu koda gömülü değil: config.json'daki
// "test_accuracy" alanından /health ile gelir (testDogrulugu sözlüğü).
const MODELLER = {
  efficientnetb0: { ad: "EfficientNet-B0" },
  resnet18:       { ad: "ResNet-18" },
};
let testDogrulugu = {};  // { efficientnetb0: 0.9867, resnet18: 0.9878 } — /health'ten
const modelAdiBul = (id) => (MODELLER[id] ? MODELLER[id].ad : id);

// ---------- Kısayollar ----------
const $ = (id) => document.getElementById(id);
const ekranlar = { home: $("screen-home"), analyze: $("screen-analyze"), result: $("screen-result") };

// ---------- Uygulama durumu ----------
let aktifEkran = "home";
let iptalKontrol = null;    // AbortController (devam eden istek)
let sonGonderilen = null;   // "Tekrar dene" için hazırlanmış fotoğraf
let onizlemeUrl = null;     // URL.createObjectURL ile oluşturulan önizleme adresi
let seciliModel = localStorage.getItem("fc-model") || "efficientnetb0"; // ana sayfadaki seçim
let kullanilanModel = seciliModel;  // son isteğin gönderildiği model (sonuç ekranında gösterilir)
let yukluModeller = new Set(Object.keys(MODELLER)); // /health'e göre güncellenir
let sonSonuc = null;
let tumunuGoster = false;

// ---------- Yardımcılar ----------
/** 0.961 → "%96,1" (Türkçe ondalık virgül) */
const yuzdeOndalik = (p) => "%" + (p * 100).toFixed(1).replace(".", ",");
/** 0.961 → "%96" */
const yuzdeTam = (p) => "%" + Math.round(p * 100);
/** "taze_elma" → "Taze elma" */
const sinifAdi = (sinif) => {
  const [durum, meyve] = sinif.split("_");
  return `${DURUM_TR[durum] ?? durum} ${MEYVE_TR[meyve] ?? meyve}`;
};
const simge = (id) => `<svg class="ic" aria-hidden="true"><use href="#${id}"/></svg>`;

// ---------- Ekran geçişleri ----------
function ekranGoster(ad) {
  // Ana sayfadan çıkarken geçmişe bir kayıt ekle → telefonun geri tuşu ana sayfaya döner
  if (aktifEkran === "home" && ad !== "home") history.pushState({ fc: ad }, "");
  else if (ad !== "home") history.replaceState({ fc: ad }, "");

  for (const [k, el] of Object.entries(ekranlar)) el.hidden = k !== ad;
  aktifEkran = ad;
  window.scrollTo(0, 0);
}

function anaSayfayaDon() {
  if (iptalKontrol) iptalKontrol.abort();   // devam eden istek varsa iptal et
  for (const [k, el] of Object.entries(ekranlar)) el.hidden = k !== "home";
  aktifEkran = "home";
  window.scrollTo(0, 0);
}

/** Uygulama içi geri/iptal butonları: geçmiş kaydını da geri al */
function geriGit() {
  if (history.state && history.state.fc) history.back(); // popstate → anaSayfayaDon()
  else anaSayfayaDon();
}
window.addEventListener("popstate", anaSayfayaDon);

// ---------- Model seçimi ----------
const modelRadyolari = document.querySelectorAll('input[name="model"]');

/** Seçili modeli uygula: radyo, üst bardaki etiket, alttaki doğruluk satırı */
function modelSec(id) {
  if (!MODELLER[id]) id = "efficientnetb0";
  seciliModel = id;
  localStorage.setItem("fc-model", id);
  modelRadyolari.forEach((r) => { r.checked = r.value === id; });
  $("model-pill").textContent = MODELLER[id].ad;
  // 0.9878 → "%98,8" (tek ondalık, Türkçe virgül); değer yoksa sadece "12 sınıf"
  const acc = testDogrulugu[id];
  $("foot-acc").textContent = typeof acc === "number" ? `Test doğruluğu ${yuzdeOndalik(acc)} · 12 sınıf` : "12 sınıf";
}
modelRadyolari.forEach((r) => r.addEventListener("change", () => r.checked && modelSec(r.value)));
modelSec(seciliModel);

// ---------- Sunucu durumu (/health) ----------
async function saglikKontrol() {
  try {
    const r = await fetch("health");
    const h = await r.json();
    const liste = h.modeller || [];
    yukluModeller = new Set(liste.filter((m) => m.yuklu).map((m) => m.id));
    testDogrulugu = Object.fromEntries(liste.map((m) => [m.id, m.test_dogrulugu]));
    // Yüklenemeyen modelin seçeneği devre dışı (üstü çizili) görünsün
    modelRadyolari.forEach((r) => {
      r.disabled = !yukluModeller.has(r.value);
      r.parentElement.title = r.disabled ? "Bu model yüklenemedi" : "";
    });
    // Hiçbir model yoksa kırmızı bant; seçili model yoksa yüklü olana geç
    $("model-banner").hidden = yukluModeller.size > 0;
    if (!yukluModeller.has(seciliModel) && yukluModeller.size > 0) {
      modelSec(yukluModeller.has(h.varsayilan) ? h.varsayilan : [...yukluModeller][0]);
    } else {
      modelSec(seciliModel);  // doğruluk satırını sunucudan gelen değerle yenile
    }
  } catch {
    $("model-banner").hidden = false;
  }
}

/** Sonuç ekranındaki karşılaştırma için "diğer" model (yüklüyse) */
function digerModel(id) {
  const d = Object.keys(MODELLER).find((k) => k !== id);
  return d && yukluModeller.has(d) ? d : null;
}

// ---------- Fotoğraf seçme ----------
const kameraInput = $("input-camera");
const galeriInput = $("input-gallery");

$("btn-camera").addEventListener("click", () => kameraInput.click());
$("btn-gallery").addEventListener("click", () => galeriInput.click());
$("dropzone").addEventListener("click", () => kameraInput.click());
$("btn-new").addEventListener("click", () => kameraInput.click());

for (const input of [kameraInput, galeriInput]) {
  input.addEventListener("change", () => {
    const dosya = input.files && input.files[0];
    input.value = "";             // aynı dosya tekrar seçilebilsin
    if (dosya) dosyaIsle(dosya);
  });
}

// Sürükle-bırak (masaüstü)
const dz = $("dropzone");
["dragenter", "dragover"].forEach((t) =>
  dz.addEventListener(t, (e) => { e.preventDefault(); dz.classList.add("is-over"); }));
["dragleave", "dragend", "drop"].forEach((t) =>
  dz.addEventListener(t, () => dz.classList.remove("is-over")));
dz.addEventListener("drop", (e) => {
  e.preventDefault();
  const dosya = e.dataTransfer.files && e.dataTransfer.files[0];
  if (dosya) dosyaIsle(dosya);
});
// Alanın dışına bırakılan dosya tarayıcıda açılıp sayfadan çıkılmasın
["dragover", "drop"].forEach((t) => window.addEventListener(t, (e) => e.preventDefault()));

// ---------- Fotoğrafı küçült (canvas, JPEG) ----------
/**
 * Uzun kenarı en fazla 1024 px olacak şekilde küçültür.
 * imageOrientation: "from-image" → telefonun EXIF yönü tarayıcıda da uygulanır,
 * böylece önizleme dik görünür. (Sunucu ayrıca EXIF düzeltmesi yapıyor.)
 * Tarayıcı dosyayı çözemezse null döner; o zaman orijinal dosya gönderilir.
 */
async function fotoHazirla(dosya) {
  let bmp;
  try {
    bmp = await createImageBitmap(dosya, { imageOrientation: "from-image" });
  } catch {
    return null;
  }
  const oran = Math.min(1, MAKS_KENAR / Math.max(bmp.width, bmp.height));
  const w = Math.round(bmp.width * oran);
  const h = Math.round(bmp.height * oran);
  const canvas = document.createElement("canvas");
  canvas.width = w;
  canvas.height = h;
  const ctx = canvas.getContext("2d");
  ctx.fillStyle = "#fff";           // şeffaf PNG'ler beyaz zemine otursun
  ctx.fillRect(0, 0, w, h);
  ctx.drawImage(bmp, 0, 0, w, h);
  bmp.close && bmp.close();
  const blob = await new Promise((res) => canvas.toBlob(res, "image/jpeg", JPEG_KALITE));
  return blob ? { blob, w, h } : null;
}

// ---------- Analiz ekranı: ilerleme ----------
function ilerleme(yuzde) {
  const p = Math.max(0, Math.min(100, Math.round(yuzde)));
  $("progress-fill").style.setProperty("--w", p + "%");
  $("progress-pct").textContent = "%" + p;
  $("progress-bar").setAttribute("aria-valuenow", p);
}

/** Adım durumu: n'den öncekiler ✓, n. adım dönen halka, sonrakiler boş */
function adim(n) {
  document.querySelectorAll(".step").forEach((li) => {
    const s = Number(li.dataset.step);
    li.classList.toggle("is-done", s < n);
    li.classList.toggle("is-active", s === n);
    li.querySelector(".step-ic").innerHTML = s < n ? simge("i-check") : "";
  });
}

// ---------- Ana akış ----------
async function dosyaIsle(dosya) {
  // 1) Analiz ekranını aç, önizlemeyi göster
  if (onizlemeUrl) URL.revokeObjectURL(onizlemeUrl);
  $("analyze-img").removeAttribute("src");
  $("analyze-size").textContent = "—";
  ilerleme(0);
  adim(1);
  $("analyze-title").textContent = `Analiz ediliyor · ${modelAdiBul(seciliModel)}`;
  ekranGoster("analyze");

  const hazir = await fotoHazirla(dosya);
  if (aktifEkran !== "analyze") return; // kullanıcı bu sırada geri döndüyse

  const gonderilecek = hazir ? hazir.blob : dosya;
  onizlemeUrl = URL.createObjectURL(gonderilecek);
  $("analyze-img").src = onizlemeUrl;
  $("analyze-size").textContent = hazir ? `${hazir.w} × ${hazir.h} px` : "Orijinal dosya";

  sonGonderilen = gonderilecek;
  adim(2);          // 1. adım ✓: fotoğraf uygulamaya yüklendi
  await tahminEt(gonderilecek);
}

/**
 * Fotoğrafı /predict'e gönderir.
 * Yükleme ilerlemesini görebilmek için XMLHttpRequest kullanılıyor; iptal ise
 * AbortController ile yapılıyor (signal tetiklenince xhr.abort()).
 *   - Fotoğraf tarayıcıda okunup küçültüldü: 1. adım ✓ (dosyaIsle içinde)
 *   - Yükleme sürerken: 2. adım aktif, çubuk %10 → %60
 *   - Yükleme bitti, istek sunucuya ulaştı: 2. adım ✓, 3. adım (model) aktif
 *   - Yanıt geldi: 3. adım ✓ ve sonuç ekranı
 */
function istekGonder(blob, modelId, signal) {
  return new Promise((resolve, reject) => {
    const xhr = new XMLHttpRequest();
    let bekleme = null;  // yanıt beklerken çubuğu ilerleten zamanlayıcı
    const form = new FormData();
    form.append("file", blob, "foto.jpg");
    form.append("model", modelId);   // hangi modelle tahmin yapılacak

    xhr.open("POST", "predict");
    xhr.responseType = "json";
    xhr.upload.onprogress = (e) => {
      if (e.lengthComputable) ilerleme(10 + 50 * (e.loaded / e.total));
    };
    xhr.upload.onload = () => {
      // Fotoğrafın tamamı sunucuya ulaştı → sunucu 224×224'e hazırlayıp modeli çalıştırıyor
      adim(3);
      ilerleme(70);
      // Yanıt beklenirken çubuk %90'a kadar yavaşça ilerlesin (donmuş görünmesin)
      let p = 70;
      bekleme = setInterval(() => { if (p < 90) ilerleme(p += 2); }, 200);
    };
    xhr.onloadend = () => clearInterval(bekleme);
    xhr.onload = () => resolve({ status: xhr.status, body: xhr.response });
    xhr.onerror = () => reject(new Error("ag"));
    xhr.onabort = () => reject(new DOMException("İptal edildi", "AbortError"));
    signal.addEventListener("abort", () => xhr.abort());

    adim(2);
    ilerleme(10);
    xhr.send(form);
  });
}

async function tahminEt(blob, modelId = seciliModel) {
  kullanilanModel = modelId;
  $("analyze-title").textContent = `Analiz ediliyor · ${modelAdiBul(modelId)}`;
  iptalKontrol = new AbortController();
  const kontrol = iptalKontrol;
  const baslangic = performance.now();

  let sonuc;
  try {
    const { status, body } = await istekGonder(blob, modelId, kontrol.signal);
    if (status === 200 && body && body.sinif) sonuc = { ok: true, veri: body };
    else sonuc = { ok: false, mesaj: (body && body.hata) || `Beklenmeyen bir hata oluştu (kod ${status}).` };
  } catch (e) {
    if (e.name === "AbortError") return;    // kullanıcı iptal etti: ana sayfaya zaten dönüldü
    sonuc = { ok: false, mesaj: "Sunucuya ulaşılamadı. İnternet bağlantını kontrol edip tekrar dene." };
  } finally {
    if (iptalKontrol === kontrol) iptalKontrol = null;
  }

  // Bitti: 3. adım ✓ ve %100; ekran çok hızlı kaybolmasın diye kısa bir bekleme
  adim(4);
  ilerleme(100);
  const kalan = MIN_ANALIZ_MS - (performance.now() - baslangic);
  if (kalan > 0) await new Promise((r) => setTimeout(r, kalan));
  if (kontrol.signal.aborted || aktifEkran !== "analyze") return;

  sonuc.ok ? sonucGoster(sonuc.veri) : hataGoster(sonuc.mesaj);
}

// ---------- Sonuç ekranı ----------
function sonucGoster(v) {
  sonSonuc = v;
  tumunuGoster = false;

  // Öncelik: "emin değilim" (güven eşiğin altında) → taze/çürük sonucundan önce gelir
  const anahtar = !v.emin ? "emin_degil" : v.taze_mi ? "taze" : "curuk";
  const d = DURUMLAR[anahtar];
  const meyveKucuk = v.meyve.toLocaleLowerCase("tr-TR");   // "Bu elma", "Bu üzüm"

  $("result-img").src = onizlemeUrl;
  $("result-preview").classList.toggle("is-unsure", anahtar === "emin_degil");

  $("r-fruit").textContent = anahtar === "emin_degil" ? `${v.meyve} (?)` : v.meyve;
  const rozet = $("r-badge");
  rozet.className = "badge " + d.cls;
  rozet.innerHTML = simge(d.icon) + `<span>${d.label}</span>`;

  $("r-conf").textContent = yuzdeTam(v.guven);
  const bar = $("r-bar");
  bar.style.setProperty("--w", v.guven * 100 + "%");
  bar.style.setProperty("--c", d.bar);

  $("r-text").textContent = {
    taze: `Bu ${meyveKucuk} taze görünüyor. Yüzeyinde bozulma belirtisi bulunamadı.`,
    curuk: `Bu ${meyveKucuk} bozulma belirtileri gösteriyor. Tüketmemeni öneririz.`,
    emin_degil: "Model bu fotoğraftan emin olamadı (güven %90’ın altında). Daha net bir fotoğrafla tekrar dene.",
  }[anahtar];
  $("r-tips").hidden = anahtar !== "emin_degil";

  const sure = String(v.sure_ms).replace(".", ",");
  $("r-meta").textContent = `${modelAdiBul(kullanilanModel)} · ${sure} ms`;
  olasiliklariCiz(d.bar);

  $("btn-new-label").textContent = anahtar === "emin_degil" ? "Tekrar çek" : "Yeni fotoğraf çek";
  $("result-ok").hidden = false;
  $("result-error").hidden = true;
  $("btn-new").hidden = false;

  // Aynı fotoğrafı diğer modelle dene (karşılaştırma için)
  const diger = digerModel(kullanilanModel);
  $("btn-other").hidden = !diger;
  if (diger) $("btn-other-label").textContent = `Aynı fotoğrafı ${modelAdiBul(diger)} ile dene`;
  ekranGoster("result");
  $("result-ok").focus({ preventScroll: true }); // ekran okuyucu sonucu duyursun
}

/** Detaylar: en yüksek 3 sınıf (ya da "Tümünü göster" ile 12 sınıfın hepsi) */
function olasiliklariCiz(ilkRenk) {
  const sirali = Object.entries(sonSonuc.tum_olasiliklar).sort((a, b) => b[1] - a[1]);
  const gosterilen = tumunuGoster ? sirali : sirali.slice(0, 3);
  $("r-probs").innerHTML = gosterilen
    .map(([sinif, p], i) => `
      <li class="prob">
        <span>${sinifAdi(sinif)}</span>
        <span class="bar" aria-hidden="true"><span class="bar-fill" style="display:block; --w:${(p * 100).toFixed(1)}%; --c:${i === 0 ? ilkRenk : DIGER_BAR}"></span></span>
        <span class="prob-val">${yuzdeOndalik(p)}</span>
      </li>`)
    .join("");
  const t = $("r-toggle");
  t.textContent = tumunuGoster ? "Daha az göster" : "Tümünü göster (12 sınıf)";
  t.setAttribute("aria-expanded", String(tumunuGoster));
}

$("r-toggle").addEventListener("click", () => {
  tumunuGoster = !tumunuGoster;
  const anahtar = !sonSonuc.emin ? "emin_degil" : sonSonuc.taze_mi ? "taze" : "curuk";
  olasiliklariCiz(DURUMLAR[anahtar].bar);
});

// ---------- Hata ----------
function hataGoster(mesaj) {
  $("result-img").src = onizlemeUrl;
  $("result-preview").classList.remove("is-unsure");
  $("error-msg").textContent = mesaj;
  $("result-ok").hidden = true;
  $("result-error").hidden = false;
  $("btn-other").hidden = true;
  $("btn-new-label").textContent = "Yeni fotoğraf çek";
  ekranGoster("result");
  $("result-error").focus({ preventScroll: true });
}

$("btn-retry").addEventListener("click", async () => {
  if (!sonGonderilen) return anaSayfayaDon();
  ilerleme(10);
  adim(2);          // fotoğraf zaten hazır; doğrudan gönderme adımından başla
  ekranGoster("analyze");
  await tahminEt(sonGonderilen, kullanilanModel);
});

$("btn-other").addEventListener("click", async () => {
  const diger = digerModel(kullanilanModel);
  if (!sonGonderilen || !diger) return;
  $("analyze-img").src = onizlemeUrl;
  ilerleme(10);
  adim(2);
  ekranGoster("analyze");
  await tahminEt(sonGonderilen, diger);
});

// ---------- Geri / iptal ----------
$("analyze-back").addEventListener("click", geriGit);
$("btn-cancel").addEventListener("click", geriGit);
$("result-back").addEventListener("click", geriGit);

// ---------- Başlangıç ----------
saglikKontrol();
