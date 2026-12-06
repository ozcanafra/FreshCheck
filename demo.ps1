# FreshCheck yedek demo: uygulamayı yerelde başlatır ve ngrok ile HTTPS adresi açar.
# Kullanım:  powershell -ExecutionPolicy Bypass -File .\demo.ps1
# Durdurmak: Ctrl+C (uygulama ve tünel birlikte kapanır)
param(
    [int]$Port = 8000,
    [string]$Python = $(if ($env:PYTHON) { $env:PYTHON } else { "python" })
)

$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot

function Yaz-Hata($mesaj) { Write-Host "HATA: $mesaj" -ForegroundColor Red; exit 1 }

# 1. ngrok hazır mı?
$ngrok = (Get-Command ngrok -ErrorAction SilentlyContinue).Source
if (-not $ngrok) { Yaz-Hata "ngrok bulunamadı. Kurulum: winget install --id Ngrok.Ngrok -e --source winget" }
$ErrorActionPreference = "Continue"   # PS 5.1: native stderr Stop modunda betiği keser
& $ngrok config check *> $null
$tokenYok = $LASTEXITCODE -ne 0
$ErrorActionPreference = "Stop"
if ($tokenYok) {
    Yaz-Hata "ngrok authtoken ayarlı değil. https://dashboard.ngrok.com/get-started/your-authtoken adresinden alıp çalıştırın: ngrok config add-authtoken <TOKEN>"
}

# 2. Port ve önceki ngrok boş mu?
if (Get-NetTCPConnection -LocalPort $Port -State Listen -ErrorAction SilentlyContinue) {
    Yaz-Hata "$Port portu kullanımda. Önceki demoyu kapatın ya da -Port 8001 verin."
}
if (Get-Process ngrok -ErrorAction SilentlyContinue) {
    Yaz-Hata "Zaten çalışan bir ngrok var (ücretsiz hesapta aynı anda tek tünel). Onu kapatıp tekrar deneyin."
}

$logDir = Join-Path $env:TEMP "freshcheck-demo"
New-Item -ItemType Directory -Force $logDir | Out-Null
$sunucu = $null; $tunel = $null

try {
    # 3. Uygulamayı başlat
    Write-Host "Uygulama başlatılıyor (port $Port)..."
    $sunucu = Start-Process $Python -PassThru -WindowStyle Hidden `
        -ArgumentList "-m", "uvicorn", "app.main:app", "--host", "127.0.0.1", "--port", "$Port" `
        -RedirectStandardOutput "$logDir\uvicorn.out.log" -RedirectStandardError "$logDir\uvicorn.err.log"

    $saglik = $null
    for ($i = 0; $i -lt 60 -and -not $saglik; $i++) {
        Start-Sleep -Seconds 1
        if ($sunucu.HasExited) { Yaz-Hata "Uygulama kapandı. Günlük: $logDir\uvicorn.err.log" }
        try { $saglik = Invoke-RestMethod "http://127.0.0.1:$Port/health" -TimeoutSec 2 } catch {}
    }
    if (-not $saglik) { Yaz-Hata "Uygulama 60 sn içinde açılmadı. Günlük: $logDir\uvicorn.err.log" }
    foreach ($m in $saglik.modeller) {
        $durum = if ($m.yuklu) { "yüklü" } else { "YÜKLENEMEDİ" }
        Write-Host ("  {0,-16} {1}" -f $m.ad, $durum) -ForegroundColor $(if ($m.yuklu) { "Green" } else { "Red" })
    }
    if (-not $saglik.model_yuklu) { Write-Host "UYARI: varsayılan model yüklenemedi, arayüz kırmızı uyarı gösterecek." -ForegroundColor Yellow }

    # 4. Tüneli aç
    Write-Host "ngrok tüneli açılıyor..."
    $tunel = Start-Process $ngrok -PassThru -WindowStyle Hidden `
        -ArgumentList "http", "$Port", "--log", "$logDir\ngrok.log"

    $adres = $null
    for ($i = 0; $i -lt 30 -and -not $adres; $i++) {
        Start-Sleep -Seconds 1
        if ($tunel.HasExited) { Yaz-Hata "ngrok kapandı. Günlük: $logDir\ngrok.log" }
        try {
            $adres = (Invoke-RestMethod "http://127.0.0.1:4040/api/tunnels" -TimeoutSec 2).tunnels |
                Where-Object { $_.public_url -like "https://*" } | Select-Object -First 1 -ExpandProperty public_url
        } catch {}
    }
    if (-not $adres) { Yaz-Hata "ngrok adresi alınamadı. Günlük: $logDir\ngrok.log" }

    try { Set-Clipboard $adres } catch {}
    Write-Host ""
    Write-Host "  FreshCheck yayında:" -ForegroundColor Green
    Write-Host "  $adres" -ForegroundColor Cyan
    Write-Host "  (adres panoya kopyalandı; bu bilgisayarda: http://127.0.0.1:$Port)"
    Write-Host ""
    Write-Host "  İlk açılışta ngrok bir uyarı sayfası gösterir: 'Visit Site' düğmesine basın."
    Write-Host "  Durdurmak için Ctrl+C."
    Write-Host ""

    while (-not $sunucu.HasExited -and -not $tunel.HasExited) { Start-Sleep -Seconds 2 }
    if ($sunucu.HasExited) { Write-Host "Uygulama beklenmedik şekilde kapandı. Günlük: $logDir\uvicorn.err.log" -ForegroundColor Red }
    if ($tunel.HasExited) { Write-Host "ngrok beklenmedik şekilde kapandı. Günlük: $logDir\ngrok.log" -ForegroundColor Red }
}
finally {
    foreach ($p in @($tunel, $sunucu)) {
        if ($p -and -not $p.HasExited) { Stop-Process -Id $p.Id -Force -ErrorAction SilentlyContinue }
    }
    Write-Host "Demo kapatıldı."
}
