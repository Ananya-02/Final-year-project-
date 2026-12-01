# IS-MLPH pipeline. Every step can resume, and the script stops at the first step that fails.
#
#   .\run.ps1 test     all unit tests
#   .\run.ps1 stage1   wait for the downloads, then build the data, labels and baseline scores
#   .\run.ps1 stage2   train, evaluate, ablate and draw (needs data\labels_checked.txt)
#
# labels_checked.txt is written only after labelled examples have been looked at. See DECISIONS.md.
param([Parameter(Mandatory = $true)][ValidateSet('test', 'stage1', 'stage2')][string]$Stage)

$root = $PSScriptRoot
$py = Join-Path $root '.venv\Scripts\python.exe'
$env:PYTHONIOENCODING = 'utf-8'

function Test-Running([string]$Pattern) {
    @(Get-CimInstance Win32_Process -Filter "Name='python.exe'" |
        Where-Object { $_.CommandLine -match $Pattern }).Count -gt 0
}

function Invoke-Step([string]$Name, [string]$Script, [string[]]$Rest = @()) {
    $log = Join-Path $root "logs\$Name.log"
    Write-Output "$(Get-Date -Format 'dd-MM HH:mm:ss') start $Name"
    & $py -u (Join-Path $root "scripts\$Script") @Rest > $log 2> "$log.err"
    $code = $LASTEXITCODE
    Write-Output "$(Get-Date -Format 'dd-MM HH:mm:ss') $Name exit $code"
    if ($code -ne 0) {
        Get-Content $log -Tail 8
        Get-Content "$log.err" -Tail 15
        exit $code
    }
}

# Waits while the job runs, then needs a DONE line that matches $Good in its log.
function Wait-Job2([string]$Label, [string]$Pattern, [string]$Log, [string]$Good, [double]$MaxHours = 10) {
    $path = Join-Path $root "logs\$Log"
    $limit = (Get-Date).AddHours($MaxHours)
    Write-Output "$(Get-Date -Format 'dd-MM HH:mm:ss') waiting for $Label"
    while (Test-Running $Pattern) {
        if ((Get-Date) -gt $limit) { Write-Output "$Label is still running after $MaxHours h"; exit 1 }
        Start-Sleep -Seconds 60
    }
    if (-not (Test-Path $path) -or -not (Select-String -Path $path -Pattern $Good -Quiet)) {
        Write-Output "$Label stopped before it finished:"
        if (Test-Path $path) { Get-Content $path -Tail 8 }
        exit 1
    }
    Write-Output "$(Get-Date -Format 'dd-MM HH:mm:ss') $Label is complete"
}

if ($Stage -eq 'test') {
    & $py -m pytest (Join-Path $root 'tests') -q -W ignore -p no:cacheprovider
    exit $LASTEXITCODE
}

if ($Stage -eq 'stage1') {
    Wait-Job2 'SAGI-D download' 'download_sagid\.py' 'sagid_download.log' '^DONE .*failed=0 stopped=False'
    Wait-Job2 'harmless copies' 'make_harmless\.py' 'make_harmless.log' '^DONE photos (\d+)/\1,'
    Wait-Job2 'TGIF2 download' 'download_tgif2\.py' 'tgif2_download.log' '^DONE pairs='
    Wait-Job2 'DISC21 download' 'download_disc21\.py' 'disc21_download.log' '^DONE (\d+)/\1 images'
    # the real-data trial writes to the same caches, so it has to end first (its result does not matter)
    while (Test-Running '(extract_features|compute_semantic_delta|label_data|train)\.py') { Start-Sleep -Seconds 30 }
    Invoke-Step 'final_manifest' 'build_manifest.py'
    Invoke-Step 'final_features' 'extract_features.py'
    Invoke-Step 'final_clip' 'compute_semantic_delta.py'
    Invoke-Step 'final_labels' 'label_data.py'
    Invoke-Step 'final_shortcuts' 'check_shortcuts.py'
    Invoke-Step 'final_baselines' 'score_baselines.py'
    Write-Output 'stage 1 finished. Look at labelled examples before stage 2.'
    exit 0
}

if ($Stage -eq 'stage2') {
    if (-not (Test-Path (Join-Path $root 'data\labels_checked.txt'))) {
        Write-Output 'Not started: the labelled examples have not been checked (data\labels_checked.txt).'
        exit 1
    }
    Invoke-Step 'train_main' 'train.py' @('--run', 'main')
    # reduced reimplementation; it has to be scored before the first evaluation
    Invoke-Step 'madphash_train' 'madphash_lite.py' @('train')
    Invoke-Step 'madphash_score' 'madphash_lite.py' @('score')
    Invoke-Step 'eval_main' 'evaluate.py' @('--run', 'main')
    Invoke-Step 'eval_robustness' 'evaluate_extra.py' @('--run', 'main', 'robustness')
    Invoke-Step 'eval_distractors' 'evaluate_extra.py' @('--run', 'main', 'distractors')
    Invoke-Step 'eval_whitebox' 'whitebox.py' @('--run', 'main')
    $configs = Get-ChildItem (Join-Path $root 'configs') -Filter '*.yaml' |
        Where-Object { $_.BaseName -match '^(ablate|bits)_' } | Sort-Object Name
    foreach ($c in $configs) {
        Invoke-Step "train_$($c.BaseName)" 'train.py' @('--run', $c.BaseName, '--config', $c.FullName)
        Invoke-Step "eval_$($c.BaseName)" 'evaluate.py' @('--run', $c.BaseName)
    }
    # sensitivity check with the spec's median rule: its own labels, model and evaluation
    Invoke-Step 'median_labels' 'make_median_labels.py'
    Invoke-Step 'train_median_rule' 'train.py' @('--run', 'median_rule', '--labels', 'data/labeled_median.parquet')
    Invoke-Step 'eval_median_rule' 'evaluate.py' @('--run', 'median_rule', '--labels', 'data/labeled_median.parquet')
    Invoke-Step 'figures' 'make_figures.py' @('--run', 'main')
    Invoke-Step 'summary' 'summarise_results.py'
    Write-Output 'stage 2 finished.'
    exit 0
}
