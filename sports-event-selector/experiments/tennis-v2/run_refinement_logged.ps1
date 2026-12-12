$ErrorActionPreference = 'Stop'
$runner = Join-Path $PSScriptRoot 'refine_gemini.py'
$data = Join-Path $PSScriptRoot 'tennis-score-first/data/tenniset_keyframes3'
$python = Join-Path $env:USERPROFILE '.cache/codex-runtimes/codex-primary-runtime/dependencies/python/python.exe'
if (-not (Test-Path -LiteralPath $python)) { $python = (Get-Command python -ErrorAction Stop).Source }
$folder = Join-Path $PSScriptRoot ('experiment_logs/' + (Get-Date -Format 'yyyyMMdd-HHmmss-fff'))
New-Item -ItemType Directory -Path $folder -Force | Out-Null
$log = Join-Path $folder 'terminal.log'
Write-Host "Terminal log: $log"
"UTC start: $([DateTime]::UtcNow.ToString('o'))" | Out-File $log
if (-not $env:GEMINI_API_KEY) { $env:GEMINI_API_KEY = [Environment]::GetEnvironmentVariable('GEMINI_API_KEY', 'User') }
if (-not $env:GEMINI_API_KEY) { throw 'GEMINI_API_KEY is missing from this PowerShell session and user environment.' }
"Command: $python -u $runner --data $data" | Tee-Object -FilePath $log -Append
$ErrorActionPreference = 'Continue'
& $python -u $runner --data $data 2>&1 | ForEach-Object { $_.ToString() } | Tee-Object -FilePath $log -Append
$code = $LASTEXITCODE
"Exit code: $code" | Tee-Object -FilePath $log -Append
exit $code
