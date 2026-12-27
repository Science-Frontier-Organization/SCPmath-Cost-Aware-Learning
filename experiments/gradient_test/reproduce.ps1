# Python 3.12, NumPy, PyTorch CPU and SentencePiece. No GPU or paid endpoint.
param([string]$Python='python',[switch]$Fetch,[switch]$Plot,[switch]$LocalRuntime,[switch]$SummaryOnly)
$ErrorActionPreference='Stop'
$savedEnv = @{}
foreach ($key in 'PYTHONPATH','STORY_THREADS','PYTHONUTF8','OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS') {
    $savedEnv[$key] = [System.Environment]::GetEnvironmentVariable($key, 'Process')
}
Push-Location -LiteralPath $PSScriptRoot
try {
    if ($LocalRuntime) {
        $bin = Split-Path (Get-Command pdfinfo).Source
        $Python = (Resolve-Path "$bin/../../../../python/python.exe").Path
        $env:PYTHONPATH = "$PSScriptRoot/tmp/deps;$PSScriptRoot/tmp/tokenizer"
    }
    if ($Fetch) {
        hf download karpathy/tinyllamas stories260K/stories260K.bin stories260K/tok512.model --revision 0bd21da7698eaf29a0d7de3992de8a46ef624add --local-dir ./assets
        if ($LASTEXITCODE -ne 0) {throw 'Weights download failed'}
        hf download roneneldan/TinyStories TinyStories-valid.txt --type dataset --revision f54c09fd23315a6f9c86f9dc80f725de7d8f9c64 --local-dir ./assets
        if ($LASTEXITCODE -ne 0) {throw 'Corpus download failed'}
    }
    $env:STORY_THREADS='1'
    $env:PYTHONUTF8='1'
    $env:OMP_NUM_THREADS='2'
    $env:MKL_NUM_THREADS='2'
    $env:OPENBLAS_NUM_THREADS='1'
    function Invoke-GradientExperimentStage {
        param([string]$File, [string[]]$Options)
        & $Python -B -u $File @Options
        if ($LASTEXITCODE -ne 0) {throw "Failed stage $File"}
    }
    if (!$SummaryOnly) {
        Invoke-GradientExperimentStage 'model.py'
        Invoke-GradientExperimentStage 'certificate/certificate.py'
        Invoke-GradientExperimentStage 'experiment.py'
        Invoke-GradientExperimentStage 'matched.py' @('--select-only')
        Invoke-GradientExperimentStage 'matched.py'
        Invoke-GradientExperimentStage 'probe.py'
        Invoke-GradientExperimentStage 'sweep.py'
    }
    Invoke-GradientExperimentStage 'summarize.py'
    if ($Plot) {Invoke-GradientExperimentStage 'figure.py'}
}
finally {
    foreach ($key in $savedEnv.Keys) {
        [System.Environment]::SetEnvironmentVariable($key, $savedEnv[$key], 'Process')
    }
    Pop-Location
}
