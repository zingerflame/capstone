$ErrorActionPreference = 'Stop'
$runner = Join-Path $PSScriptRoot 'test_vertex_v2.py'
$python = Join-Path $env:USERPROFILE '.cache/codex-runtimes/codex-primary-runtime/dependencies/python/python.exe'
if (-not (Test-Path -LiteralPath $python)) { $python = (Get-Command python -ErrorAction Stop).Source }
$folder = Join-Path $PSScriptRoot ('experiment_logs/' + (Get-Date -Format 'yyyyMMdd-HHmmss-fff'))
New-Item -ItemType Directory -Path $folder -Force | Out-Null
$log = Join-Path $folder 'terminal.log'
Write-Host "Terminal log: $log"
"UTC start: $([DateTime]::UtcNow.ToString('o'))" | Out-File $log
"Command: $python -u $runner" | Tee-Object -FilePath $log -Append
$ErrorActionPreference = 'Continue'
& $python -u $runner 2>&1 | ForEach-Object { $_.ToString() } | Tee-Object -FilePath $log -Append
$code = $LASTEXITCODE
"Exit code: $code" | Tee-Object -FilePath $log -Append
exit $code
