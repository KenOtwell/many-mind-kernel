# Launch Falcon — SKSE-facing backend for Many-Mind Kernel
# Run from any PowerShell terminal on the Gaming PC.

# Per-machine overrides from a gitignored .env next to this script (see .env.example).
$envFile = Join-Path $PSScriptRoot ".env"
if (Test-Path $envFile) {
    Get-Content $envFile | ForEach-Object {
        if ($_ -match '^\s*#') { return }
        if ($_ -match '^\s*([A-Za-z_][A-Za-z0-9_]*)\s*=\s*(.*?)\s*$') {
            Set-Item -Path "Env:$($Matches[1])" -Value $Matches[2].Trim('"')
        }
    }
}
if (-not $env:PROGENY_HOST) { $env:PROGENY_HOST = "Progeny.kenos.one" }
if (-not $env:PROGENY_PORT) { $env:PROGENY_PORT = "8001" }

# Qdrant: the dedicated 1.20.1 instance on this PC (start it with launch-qdrant2.ps1).
# The API key comes from the private key file, never from the repo.
# Defaults only: a value from .env (loaded above) or the caller's environment wins.
if (-not $env:QDRANT_HOST)      { $env:QDRANT_HOST      = "127.0.0.1" }
if (-not $env:QDRANT_REST_PORT) { $env:QDRANT_REST_PORT = "6433" }
if (-not $env:QDRANT_GRPC_PORT) { $env:QDRANT_GRPC_PORT = "6434" }
$qdrantKeyFile = Join-Path $env:USERPROFILE ".mmk\qdrant_api_key"
if (Test-Path $qdrantKeyFile) {
    $env:QDRANT_API_KEY = (Get-Content $qdrantKeyFile -Raw).Trim()
} else {
    Write-Warning "No Qdrant API key file at $qdrantKeyFile - connecting without auth."
}

Write-Host "Falcon starting - Progeny at ws://$($env:PROGENY_HOST):$($env:PROGENY_PORT)/ws"

python -m uvicorn falcon.api.server:app --host 0.0.0.0 --port 8000 --app-dir C:\Users\Ken\Projects\many-mind-kernel `
  2>&1 | Tee-Object -FilePath ".\falcon-$(Get-Date -Format yyyyMMdd-HHmmss).log"
