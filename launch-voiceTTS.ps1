# Launch voice generation server (xVASynth) for Many-Mind Kernel
# Run from any PowerShell terminal on the Gaming PC.
#
# Pinned to CCD1: logical processors 16-31, mask 0xFFFF0000 = the 32 MB-L3 CCD on the 9950X3D (SMT on),
# so CCD0 (mask 0xFFFF, 96 MB V-cache) stays free for Skyrim.
#
# History: this used `cmd /c start "" /affinity FF00 ...`. Windows PowerShell 5.1 drops the empty ""
# title argument, so `start` treated the exe path as a window title and opened a bare cmd prompt
# instead of the server; and FF00 (logical processors 8-15) sits inside CCD0 anyway.

$env:OMP_NUM_THREADS = "8"
$env:MKL_NUM_THREADS = "8"
$env:OMP_WAIT_POLICY = "PASSIVE"
$env:MKL_DYNAMIC     = "FALSE"

$dir = "C:\Users\Ken\Projects\xVASynth v3.0.0\v3.0.0"
$exe = Join-Path $dir "resources\app\cpython_cpu\server.exe"

if (-not (Test-Path $exe)) { throw "xVASynth server not found: $exe" }

# One copy only: a second server would fail to bind 8008 or share it silently.
if (Get-NetTCPConnection -LocalPort 8008 -State Listen -ErrorAction SilentlyContinue) {
    Write-Host "xVASynth is already listening on 8008 - not starting a second copy."
    return
}

$xva = Start-Process -FilePath $exe -WorkingDirectory $dir -PassThru -ErrorAction Stop
Start-Sleep -Milliseconds 800
$xva.ProcessorAffinity = [IntPtr][int64]0xFFFF0000L
Write-Host "xVASynth PID:" $xva.Id "Affinity: 0x$('{0:X}' -f $xva.ProcessorAffinity.ToInt64())"
