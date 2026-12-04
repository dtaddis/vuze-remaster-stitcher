<#
.SYNOPSIS
    Sets up Vuze Remaster Stitcher (VRS): checks the GPU and ffmpeg, creates the Python environment, fetches upscaling models.

.DESCRIPTION
    Safe to re-run: anything already in place is kept. Run it from anywhere; it works in its own folder.

    Default: the app's Python environment (PyTorch with CUDA etc., ~4.5 GB) and Real-ESRGAN 2x (67 MB).
    -FlashVSRPlus also installs FlashVSR+ turbo, the video super-resolution model the app prefers for upscaling:
    its code (OpenImagingLab/FlashVSR_Plus, Apache-2.0) in a folder beside this one, its own Python
    environment (~5 GB) and its weights (ruchangyao/FlashVSR_plus, ~7 GB).

.EXAMPLE
    .\install.ps1
.EXAMPLE
    .\install.ps1 -FlashVSRPlus
#>
param(
    [switch]$FlashVSRPlus,     # also install FlashVSR+ (the default upscaler when present)
    [switch]$SwinIR,           # also fetch SwinIR 2x (67 MB; very slow, for comparison)
    [string]$FlashVSRPlusDir = (Join-Path (Split-Path $PSScriptRoot -Parent) "flashvsr-plus")
)
$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot

function Write-Step($m) { Write-Host "`n== $m" -ForegroundColor Cyan }
function Write-Ok($m) { Write-Host "   $m" -ForegroundColor Green }
function Write-Note($m) { Write-Host "   $m" -ForegroundColor Yellow }
function Assert-Exit($what) { if ($LASTEXITCODE -ne 0) { throw "$what failed (exit code $LASTEXITCODE)" } }

function Get-File($url, $dst) {
    if (Test-Path $dst) { Write-Ok "$(Split-Path $dst -Leaf): already there"; return }
    Write-Host "   downloading $(Split-Path $dst -Leaf)"
    curl.exe -L --fail --retry 3 -o "$dst.part" $url
    Assert-Exit "download of $url"
    Move-Item -Force "$dst.part" $dst
    Write-Ok (Split-Path $dst -Leaf)
}

Write-Step "NVIDIA GPU"
if (Get-Command nvidia-smi -ErrorAction SilentlyContinue) {
    Write-Ok (nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader)
} else {
    Write-Note "nvidia-smi not found: Vuze Remaster Stitcher needs an NVIDIA GPU and driver (24 GB recommended for FlashVSR+)."
}

Write-Step "uv (Python package manager)"
if (-not (Get-Command uv -ErrorAction SilentlyContinue)) {
    $ans = Read-Host "   uv (https://docs.astral.sh/uv/) is not installed. Install it now? [Y/n]"
    if ($ans -match '^(n|no)$') { throw "uv is required" }
    powershell -NoProfile -ExecutionPolicy ByPass -Command "irm https://astral.sh/uv/install.ps1 | iex"
    Assert-Exit "uv install"
    $env:Path = "$env:USERPROFILE\.local\bin;$env:Path"
}
Write-Ok (uv --version)

Write-Step "ffmpeg"
$ff = $null
foreach ($d in @($env:VUZE_FFMPEG_DIR, "C:\Program Files\ffmpeg\bin")) {
    if ($d -and (Test-Path (Join-Path $d "ffmpeg.exe"))) { $ff = Join-Path $d "ffmpeg.exe"; break }
}
if (-not $ff) { $c = Get-Command ffmpeg -ErrorAction SilentlyContinue; if ($c) { $ff = $c.Source } }
if ($ff) {
    $enc = (& $ff -hide_banner -encoders | Out-String)
    if ($enc -match "hevc_nvenc") { Write-Ok "$ff (with NVENC)" }
    else { Write-Note "$ff has no NVIDIA encoders: install a full build, e.g. from https://www.gyan.dev/ffmpeg/builds/" }
} else {
    Write-Note "ffmpeg not found. Install a full build (e.g. https://www.gyan.dev/ffmpeg/builds/) so that"
    Write-Note "C:\Program Files\ffmpeg\bin\ffmpeg.exe exists, or put it on PATH, or set VUZE_FFMPEG_DIR."
}

Write-Step "Python environment (uv sync; a few GB the first time)"
uv sync
Assert-Exit "uv sync"
Write-Ok "ready"

Write-Step "Upscaling models (work\models\sr)"
$sr = Join-Path $PSScriptRoot "work\models\sr"
New-Item -ItemType Directory -Force $sr | Out-Null
Get-File "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.1/RealESRGAN_x2plus.pth" (Join-Path $sr "RealESRGAN_x2plus.pth")
if ($SwinIR) {
    $f = "003_realSR_BSRGAN_DFO_s64w8_SwinIR-M_x2_GAN.pth"
    Get-File "https://github.com/JingyunLiang/SwinIR/releases/download/v0.0/$f" (Join-Path $sr $f)
}

if ($FlashVSRPlus) {
    Write-Step "FlashVSR+ turbo in $FlashVSRPlusDir"
    if (-not (Get-Command git -ErrorAction SilentlyContinue)) { throw "git is needed to fetch FlashVSR+" }
    if (-not (Test-Path (Join-Path $FlashVSRPlusDir ".git"))) {
        git clone https://github.com/OpenImagingLab/FlashVSR_Plus.git $FlashVSRPlusDir
        Assert-Exit "git clone"
        git -C $FlashVSRPlusDir checkout --quiet b515ffc      # the version VRS was tested with
        Assert-Exit "git checkout"
    } else { Write-Ok "code: already there" }

    $py = Join-Path $FlashVSRPlusDir ".venv\Scripts\python.exe"
    if (-not (Test-Path $py)) {
        uv venv --python 3.12 (Join-Path $FlashVSRPlusDir ".venv")
        Assert-Exit "uv venv"
    }
    Push-Location $FlashVSRPlusDir
    try {
        uv pip install --python $py "torch==2.11.0" --index-url https://download.pytorch.org/whl/cu128
        Assert-Exit "PyTorch install"
        uv pip install --python $py "triton-windows>=3.7,<3.8" einops imageio imageio-ffmpeg numpy `
            opencv-python-headless Pillow safetensors tqdm huggingface_hub
        Assert-Exit "package install"
        # --no-deps: the attention kernels ask for "triton", which has no Windows wheel (triton-windows provides it)
        uv pip install --python $py --no-deps -e operators/flashvsr_attn -e .
        Assert-Exit "FlashVSR+ install"
        Write-Ok "environment: ready"

        $weights = @("TCDecoder.ckpt", "turbo/lq_proj_in.safetensors", "turbo/dit.safetensors")
        if (@($weights | Where-Object { -not (Test-Path (Join-Path "ckpts" $_)) }).Count -eq 0) {
            Write-Ok "weights: already there"
        } else {
            Write-Host "   downloading the weights (~7 GB)"
            & $py -c "from huggingface_hub import hf_hub_download as d; [d('ruchangyao/FlashVSR_plus', f, local_dir='ckpts') for f in ('TCDecoder.ckpt', 'turbo/lq_proj_in.safetensors', 'turbo/dit.safetensors')]"
            Assert-Exit "weights download"
            Write-Ok "weights: ready"
        }
    } finally { Pop-Location }

    $default = Join-Path (Split-Path $PSScriptRoot -Parent) "flashvsr-plus"
    if ((Resolve-Path $FlashVSRPlusDir).Path -ne (Resolve-Path $default -ErrorAction SilentlyContinue).Path) {
        Write-Note "FlashVSR+ is not in the default place: set VUZE_FLASHVSR_PLUS_REPO=$FlashVSRPlusDir before starting the app."
    }
}

Write-Step "Done"
Write-Host "   Start the editor with run.bat (or: uv run python -m editor). It opens at http://127.0.0.1:8180"
if (-not $FlashVSRPlus -and -not (Test-Path (Join-Path $FlashVSRPlusDir "ckpts\turbo\dit.safetensors"))) {
    Write-Host "   For the best upscaling, add FlashVSR+ later with: .\install.ps1 -FlashVSRPlus"
}
