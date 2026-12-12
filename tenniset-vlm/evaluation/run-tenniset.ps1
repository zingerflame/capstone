param(
    [Parameter(Mandatory, Position=0)]
    [ValidateSet('full','direct-only','compare-three')]
    [string]$Mode
)
$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath $PSScriptRoot
$scriptText = [IO.File]::ReadAllText((Join-Path $PSScriptRoot "tenniset-$Mode.sh"))
$body = [regex]::Match($scriptText, "(?ms)<<'PY'\r?\n(.*?)^PY\r?$")
if (-not $body.Success) { throw "Cannot find the Python runner in tenniset-$Mode.sh" }
$python = $env:PYTHON
if (-not $python) {
    foreach ($candidate in @('py.exe','python.exe', "$env:USERPROFILE\.cache\codex-runtimes\codex-primary-runtime\dependencies\python\python.exe")) {
        $command = Get-Command $candidate -ErrorAction SilentlyContinue | Select-Object -First 1
        if ($command -and $command.Source -notlike '*\Microsoft\WindowsApps\*') { $python = $command.Source; break }
    }
}
if (-not $python) { throw "Install Python 3 or set PYTHON to the path of your python.exe." }
$logDir = New-Item -ItemType Directory -Path 'runs/logs' -Force
$log = Join-Path $logDir.FullName ("tenniset-{0}-{1}-{2}.log" -f $Mode,(Get-Date -Format yyyyMMdd-HHmmss),$PID)
$OutputEncoding = New-Object System.Text.UTF8Encoding($false)
$env:PYTHONUTF8 = '1'
$env:PYTHONIOENCODING = 'utf-8'
"Log: $log" | Tee-Object -FilePath $log
# Windows PowerShell represents redirected native stderr as ErrorRecord objects.
$ErrorActionPreference = 'Continue'
$body.Groups[1].Value | & $python -u - 2>&1 | ForEach-Object { "$_" } | Tee-Object -FilePath $log -Append
$status = $LASTEXITCODE
"Finished with exit code $status" | Tee-Object -FilePath $log -Append
exit $status