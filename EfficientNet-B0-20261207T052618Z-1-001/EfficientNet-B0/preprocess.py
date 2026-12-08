"""data/ -> data_256/ : görselleri bir kez küçültüp kaydeder.

- Görsel sayısı DEĞİŞMEZ; sadece kısa kenar 256 px'e indirilir (en-boy oranı korunur).
- EXIF yönlendirmesi uygulanır, RGBA/paletli görseller beyaz zemine oturtulup RGB yapılır.
- Kayıplı sıkıştırma eklememek için PNG olarak kaydedilir.
- Zaten var olan çıktılar atlanır; tekrar çalıştırmak güvenlidir.

Kullanım:  python preprocess.py
"""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from PIL import Image, ImageOps

import config

VALID_EXT = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


def to_rgb(img: Image.Image) -> Image.Image:
    img = ImageOps.exif_transpose(img)
    if img.mode in ("RGBA", "LA") or (img.mode == "P" and "transparency" in img.info):
        img = img.convert("RGBA")
        bg = Image.new("RGB", img.size, (255, 255, 255))
        bg.paste(img, mask=img.split()[-1])
        return bg
    return img.convert("RGB")


def resize_short_side(img: Image.Image, short: int) -> Image.Image:
    w, h = img.size
    scale = short / min(w, h)
    new_size = (max(1, round(w * scale)), max(1, round(h * scale)))
    return img.resize(new_size, Image.Resampling.LANCZOS)


def process_one(job: tuple[str, str]) -> str:
    src, dst = map(Path, job)
    if dst.exists():
        return "skip"
    try:
        with Image.open(src) as im:
            out = resize_short_side(to_rgb(im), config.RESIZE_SHORT_SIDE)
        dst.parent.mkdir(parents=True, exist_ok=True)
        out.save(dst, format="PNG", optimize=False)
        return "ok"
    except Exception as e:  # bozuk dosya vb.
        return f"error: {src} -> {e}"


def build_jobs() -> list[tuple[str, str]]:
    jobs = []
    for split in config.SPLITS:
        for class_dir in sorted((config.RAW_DATA_DIR / split).iterdir()):
            if not class_dir.is_dir():
                continue
            used = set()
            for f in sorted(class_dir.iterdir()):
                if f.suffix.lower() not in VALID_EXT:
                    continue
                name = f.stem
                if name in used:  # aynı isimli farklı uzantılı dosya çakışması
                    name = f"{f.stem}_{f.suffix.lower().lstrip('.')}"
                used.add(name)
                dst = config.DATA_DIR / split / class_dir.name / f"{name}.png"
                jobs.append((str(f), str(dst)))
    return jobs


def main() -> None:
    jobs = build_jobs()
    print(f"{len(jobs)} görsel bulundu -> {config.DATA_DIR}")
    counts = {"ok": 0, "skip": 0}
    errors = []
    with ProcessPoolExecutor() as ex:
        for i, res in enumerate(ex.map(process_one, jobs, chunksize=32), 1):
            if res.startswith("error"):
                errors.append(res)
            else:
                counts[res] += 1
            if i % 500 == 0:
                print(f"  {i}/{len(jobs)}")
    print(f"Bitti. yeni: {counts['ok']}  atlanan: {counts['skip']}  hata: {len(errors)}")
    for e in errors:
        print("  ", e)


if __name__ == "__main__":
    main()
