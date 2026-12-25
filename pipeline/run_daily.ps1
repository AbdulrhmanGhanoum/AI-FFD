# Daily forecast: start the database, run live_predict.py and keep a log
Set-Location (Split-Path $PSScriptRoot -Parent)
New-Item -ItemType Directory -Force logs | Out-Null
$log = "logs\daily.log"
"=== $(Get-Date -Format s)" | Add-Content $log

docker start aiffd-db-restore 2>&1 | Add-Content $log
$ready = $false
foreach ($i in 1..30) {
    docker exec aiffd-db-restore pg_isready -h 127.0.0.1 -U postgres 2>&1 | Out-Null
    if ($LASTEXITCODE -eq 0) { $ready = $true; break }
    Start-Sleep 2
}
if (-not $ready) { "FAILED: database not ready. Is Docker Desktop running?" | Add-Content $log; exit 1 }

.\.venv-restore\Scripts\python.exe .\ingest\live_predict.py 2>&1 | ForEach-Object { "$_" } | Add-Content $log
if ($LASTEXITCODE -ne 0) { "FAILED: see the lines above" | Add-Content $log; exit 1 }
"OK" | Add-Content $log
