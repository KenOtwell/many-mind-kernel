# Launch the dedicated Qdrant 1.20.1 memory server for the Many-Mind Kernel.
#   REST 6433 / gRPC 6434, bound to the LAN (config-1.20.yaml), API key required.
#   (The shared 1.12.1 server for other projects is launch-qdrant.ps1 on 6333/6334.)
#
# The API key lives in ~\.mmk\qdrant_api_key (never in the repo or the yaml). It is handed to the
# server through an environment variable that is removed from this session right after launch.
# Falcon and Progeny read the same value from QDRANT_API_KEY (see launch-falcon.ps1 / launch-progeny.sh).

# Keep Qdrant on CCD1 (logical processors 16-31 = the 32 MB-L3 CCD on the 9950X3D with SMT on) so
# CCD0, the 96 MB V-cache CCD (mask 0xFFFF), stays free for Skyrim. Set $false to let Windows schedule it.
$pinToSpareCcd = $true

$root    = "C:\Tools\qdrant-mmk"
$exe     = Join-Path $root "qdrant-1.20.1-windows\qdrant.exe"
$keyFile = Join-Path $env:USERPROFILE ".mmk\qdrant_api_key"

if (-not (Test-Path $exe)) { throw "Qdrant 1.20.1 binary not found: $exe" }

# One copy only: two processes can silently share a port on Windows.
if (Get-NetTCPConnection -LocalPort 6433 -State Listen -ErrorAction SilentlyContinue) {
    Write-Host "Qdrant is already listening on 6433 - not starting a second copy."
    return
}

if (Test-Path $keyFile) {
    $env:QDRANT__SERVICE__API_KEY = (Get-Content $keyFile -Raw).Trim()
} else {
    Write-Warning "No API key file at $keyFile - starting WITHOUT authentication."
}

$proc = Start-Process -FilePath $exe `
  -ArgumentList '--config-path','config-1.20.yaml' `
  -WorkingDirectory $root -PassThru

Remove-Item Env:QDRANT__SERVICE__API_KEY -ErrorAction SilentlyContinue

if ($pinToSpareCcd) {
    Start-Sleep -Milliseconds 800
    try { $proc.ProcessorAffinity = [IntPtr][int64]0xFFFF0000L }
    catch { Write-Warning "Could not set CPU affinity: $($_.Exception.Message)" }
}
Write-Host "Qdrant 1.20.1 starting: REST http://localhost:6433  dashboard http://localhost:6433/dashboard"
