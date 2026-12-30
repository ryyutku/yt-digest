# Build the Windows app into dist-exe\yt-digest.
#
#   powershell -ExecutionPolicy Bypass -File packaging\build_exe.ps1
#   ... -CpuOnly    leave out the NVIDIA libraries (much smaller)
#
# Uses its own environment in .venv-build, so packages from your other projects
# neither slow the build down nor end up in the app. The first run downloads
# the dependencies.
param([switch]$CpuOnly, [string]$Python = "python")

$ErrorActionPreference = "Stop"
$root = Split-Path $PSScriptRoot -Parent
$venv = "$root\.venv-build"
$py = "$venv\Scripts\python.exe"
$env:PYTHONNOUSERSITE = "1"
# The programs started below inherit this, so the build gives way to other work.
(Get-Process -Id $PID).PriorityClass = "BelowNormal"

function Invoke-Step([string]$Exe, [string[]]$Arguments) {
    & $Exe @Arguments
    if ($LASTEXITCODE) { throw "$Exe failed with exit code $LASTEXITCODE" }
}

if (-not (Test-Path $py)) { Invoke-Step $Python @("-m", "venv", $venv) }
$packages = @("-e", "$root[exe]")
if (-not $CpuOnly) { $packages += "nvidia-cublas-cu12", "nvidia-cuda-runtime-cu12" }
Invoke-Step $py (@("-m", "pip", "install", "--quiet", "--disable-pip-version-check") + $packages)

# PyInstaller empties the app folder, so set aside anything the app saved there.
$app = "$root\dist-exe\yt-digest"
$kept = "$root\build-exe\kept"
$userItems = ".env", "cache", "output"
foreach ($name in $userItems) {
    if (Test-Path "$app\$name") {
        New-Item -ItemType Directory -Force $kept | Out-Null
        Move-Item "$app\$name" "$kept\$name"  # stops here if an older one is still waiting
    }
}

$env:YTD_GPU = if ($CpuOnly) { "0" } else { "1" }
Invoke-Step $py @(
    "-m", "PyInstaller", "$PSScriptRoot\yt-digest.spec", "--noconfirm",
    "--distpath", "$root\dist-exe", "--workpath", "$root\build-exe", "--log-level", "WARN"
)
foreach ($name in $userItems) {
    if (Test-Path "$kept\$name") { Move-Item "$kept\$name" "$app\$name" }
}
Write-Host "Built: $root\dist-exe\yt-digest\YT Digest.exe"
