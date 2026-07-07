# VisionQC end-to-end pipeline: train + evaluate every category found in data/mvtec
$python = Join-Path $PSScriptRoot ".venv\Scripts\python.exe"
if (-not (Test-Path $python)) { $python = "python" }

$categories = Get-ChildItem (Join-Path $PSScriptRoot "data\mvtec") -Directory |
    Where-Object { Test-Path (Join-Path $_.FullName "train\good") } |
    Select-Object -ExpandProperty Name

foreach ($cat in $categories) {
    Write-Host "=== $cat : supervised (resnet18) ===" -ForegroundColor Cyan
    & $python -m src.train_supervised --category $cat --arch resnet18 --epochs 15
    Write-Host "=== $cat : supervised (efficientnet_b0) ===" -ForegroundColor Cyan
    & $python -m src.train_supervised --category $cat --arch efficientnet_b0 --epochs 15
    Write-Host "=== $cat : autoencoder ===" -ForegroundColor Cyan
    & $python -m src.train_autoencoder --category $cat --epochs 100
    Write-Host "=== $cat : evaluate ===" -ForegroundColor Cyan
    & $python -m src.evaluate --category $cat --arch resnet18
    & $python -m src.evaluate --category $cat --arch efficientnet_b0
    Write-Host "=== $cat : data-efficiency study ===" -ForegroundColor Cyan
    & $python -m src.data_efficiency --category $cat --arch resnet18
}
& $python -m src.report
Write-Host "All done. Launch the demo:  streamlit run app.py" -ForegroundColor Green
