# Wait for baostock:10030 then resume the 2005-2026 extension collection.
# Root path is passed in via env QW_ROOT to keep this file pure ASCII.
param([string]$Root = $env:QW_ROOT)

$ErrorActionPreference = "Continue"
$py   = $Root + "\.venv\Scripts\python.exe"
$ext  = $Root + "\data\ext2005root"
$log  = $Root + "\collect_2005_watch.log"

function Log($m) {
    $line = (Get-Date -Format 'HH:mm:ss') + "  " + $m
    $line | Tee-Object -FilePath $log -Append
}

Log ("watcher start root=" + $Root)
for ($i = 1; $i -le 24; $i++) {
    $ok = Test-NetConnection -ComputerName "public-api.baostock.com" -Port 10030 -InformationLevel Quiet -WarningAction SilentlyContinue
    Log ("try#" + $i + " port10030=" + $ok)
    if ($ok) {
        Log "port open, resume collection"
        & $py ($Root + "\collect\collect.py") --root $ext --sample 200 --seed 2005 --universe-day 2005-01-04 --start 2005-01-01 --end 2026-12-04 --relogin-every 40 *>> ($Root + "\collect_2005c.log")
        Log ("collect.py exit=" + $LASTEXITCODE)
    }
    Start-Sleep -Seconds 300
}
Log "watcher end"
