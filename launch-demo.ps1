param(
    [string]$ResearchRoot = $env:SPORTS_RESEARCH_ROOT,
    [string]$Python = 'python',
    [int]$Port = 7860
)
$ErrorActionPreference = 'Stop'
if (-not $ResearchRoot) {
    $sibling = Join-Path $PSScriptRoot '../sports-event-selector'
    if (Test-Path (Join-Path $sibling 'data/tenniset_selector_vlm/examples.json')) {
        $ResearchRoot = (Resolve-Path $sibling).Path
    } else {
        $ResearchRoot = Join-Path $PSScriptRoot 'sports-event-selector'
    }
}
& $Python (Join-Path $PSScriptRoot 'GeminiLiveCommentary/Launcher.py') --research-root $ResearchRoot --port $Port
exit $LASTEXITCODE
