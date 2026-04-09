param(
    [int]$BatchSize = 4,
    [int]$Epochs = 50,
    [int]$NumWorkers = 2,
    [string]$OutputDir = "outputs\unetpp_ham10000_gpu_full",
    [string]$ResumeCheckpoint = "",
    [string]$InitCheckpoint = "",
    [string]$LossName = "bce",
    [double]$BceWeight = 0.5,
    [double]$DiceWeight = 0.5
)

$ErrorActionPreference = "Stop"
$RepoRoot = Split-Path -Parent $PSScriptRoot
Set-Location $RepoRoot

$Images = "data\raw\ham10000"
$Masks = "data\raw\ham10000_masks\HAM10000_segmentations_lesion_tschandl"
$Metadata = "data\raw\ham10000\HAM10000_metadata.csv"

$TrainArgs = @(
    "src\train_segmentation.py",
    "--images", $Images,
    "--masks", $Masks,
    "--metadata-csv", $Metadata,
    "--output-dir", $OutputDir,
    "--epochs", $Epochs,
    "--batch-size", $BatchSize,
    "--num-workers", $NumWorkers,
    "--device", "cuda",
    "--loss-name", $LossName,
    "--bce-weight", $BceWeight,
    "--dice-weight", $DiceWeight,
    "--amp"
)

if ($ResumeCheckpoint -ne "") {
    $TrainArgs += @("--resume-checkpoint", $ResumeCheckpoint)
}
if ($InitCheckpoint -ne "") {
    $TrainArgs += @("--init-checkpoint", $InitCheckpoint)
}

python @TrainArgs

python src\evaluate.py `
    --checkpoint (Join-Path $OutputDir "best.pt") `
    --split-dir $OutputDir `
    --output-dir (Join-Path $OutputDir "evaluation") `
    --splits val test `
    --batch-size $BatchSize `
    --num-workers $NumWorkers `
    --auto-threshold-split val `
    --threshold-metric lesion_iou `
    --device cuda

python src\export_inference_checkpoint.py `
    --input (Join-Path $OutputDir "best.pt") `
    --output "deploy\huggingface-space\model\best.pt"

$BenchmarkDir = "deploy\huggingface-space\assets\benchmark"
New-Item -ItemType Directory -Force -Path $BenchmarkDir | Out-Null

$EvalDir = Join-Path $OutputDir "evaluation"
if (Test-Path (Join-Path $EvalDir "evaluation_report.md")) {
    Copy-Item -LiteralPath (Join-Path $EvalDir "evaluation_report.md") -Destination (Join-Path $BenchmarkDir "evaluation_report.md") -Force
}
if (Test-Path (Join-Path $EvalDir "evaluation_metrics.csv")) {
    Copy-Item -LiteralPath (Join-Path $EvalDir "evaluation_metrics.csv") -Destination (Join-Path $BenchmarkDir "evaluation_metrics.csv") -Force
}
if (Test-Path (Join-Path $EvalDir "visualizations\test\comparison_after_enhancement.png")) {
    Copy-Item -LiteralPath (Join-Path $EvalDir "visualizations\test\comparison_after_enhancement.png") -Destination (Join-Path $BenchmarkDir "comparison_after_enhancement.png") -Force
}
Copy-Item -Path (Join-Path $EvalDir "visualizations\test\*_panel.png") -Destination $BenchmarkDir -Force -ErrorAction SilentlyContinue
