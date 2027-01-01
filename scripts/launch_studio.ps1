# Copyright 2026 Mesh2BRep Studio Contributors
# Licensed under the Apache License, Version 2.0
$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $PSScriptRoot
Set-Location $Root

$NativeExe = Join-Path $Root "src-tauri\target\release\mesh2brep-studio.exe"
if (Test-Path $NativeExe) {
    Start-Process -FilePath $NativeExe -WorkingDirectory $Root
    exit 0
}

$PyBin = $env:MESH2BREP_PYTHON
$CfgFile = Join-Path $Root "studio.config.json"
if ((-not $PyBin) -and (Test-Path $CfgFile)) {
    $cfg = Get-Content -Raw -Encoding UTF8 $CfgFile | ConvertFrom-Json
    if ($cfg.python_exe) { $PyBin = $cfg.python_exe }
}
if (-not $PyBin) { $PyBin = "python" }

$Port = 18765
$DataDir = Join-Path $Root "studio_data"
$DistDir = Join-Path $Root "frontend\dist"

$env:OPENBLAS_NUM_THREADS = "1"
$env:OMP_NUM_THREADS = "1"

# Start offline 127.0.0.1 engine cleanly (UTF-8 studio.config.json is read natively by Python!)
Start-Process -FilePath $PyBin -WorkingDirectory $Root -WindowStyle Minimized -ArgumentList @(
    "-m", "engine.cli",
    "--data-dir", $DataDir,
    "serve",
    "--port", "$Port",
    "--static-dir", $DistDir
)

# Wait up to 6s for loopback server ready
for ($i = 0; $i -lt 24; $i++) {
    try {
        $null = Invoke-RestMethod -Uri "http://127.0.0.1:$Port/api/health" -TimeoutSec 1
        break
    } catch {
        Start-Sleep -Milliseconds 250
    }
}

$edge = Get-Command msedge -ErrorAction SilentlyContinue
if ($edge) {
    Start-Process -FilePath $edge.Source -ArgumentList @("--app=http://127.0.0.1:$Port", "--window-size=1400,900")
} else {
    Start-Process "http://127.0.0.1:$Port"
}
