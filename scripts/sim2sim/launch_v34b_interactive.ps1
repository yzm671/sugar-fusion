param(
    [ValidateSet("turnL45", "straight", "turnR45", "test0")]
    [string]$Preset = "turnL45",
    [int]$Seed = 0,
    [switch]$OnboardDepth,
    [switch]$HighQuality,
    [switch]$SyncGen,
    [int]$RenderStride = 2,
    [switch]$Headless,
    [int]$Steps = 0,
    [string]$RecordMp4 = ""
)

$ErrorActionPreference = "Stop"
$FusionRoot = (Resolve-Path (Join-Path $PSScriptRoot "..\..")).Path
$Py = Join-Path $FusionRoot ".venv\Scripts\python.exe"
if (-not (Test-Path $Py)) {
    throw "Missing local Sim2Sim venv at $Py"
}

$TrackerCkpt = Join-Path $FusionRoot "outputs\CarryBox_sm_v3_4b_ft\ckpts\tracker.pt"
$GenCkpt     = Join-Path $FusionRoot "outputs\CarryBox_sm_v3_4b_ft\ckpts\generator_54d_v3_4_goaldelta.ckpt"
$BoxDir      = Join-Path $FusionRoot "data\CarryBoxUnified"
$TestDir     = Join-Path $FusionRoot "data\CarryBoxUnified_Steered_v34_test"

$env:OMP_NUM_THREADS = "4"
$env:MKL_NUM_THREADS = "4"

$argsList = @(
    (Join-Path $FusionRoot "scripts\sim2sim\run_sim2sim.py"),
    "--task", "CarryBox",
    "--mode", "autonomous",
    "--tracker_ckpt", $TrackerCkpt,
    "--generator_ckpt", $GenCkpt,
    "--descriptions_dir", (Join-Path $FusionRoot "descriptions"),
    "--seed", "$Seed",
    "--device", "cpu"
)

switch ($Preset) {
    "turnL45" {
        $argsList += @(
            "--obj_pos", "1.30", "0.25", "0.14",
            "--obj_quat", "0.996195", "0", "0", "0.087156",
            "--target_pos", "2.40", "1.20", "0.14",
            "--target_quat", "0.923880", "0", "0", "0.382683"
        )
    }
    "turnR45" {
        $argsList += @(
            "--obj_pos", "1.30", "-0.25", "0.14",
            "--obj_quat", "0.996195", "0", "0", "-0.087156",
            "--target_pos", "2.40", "-1.20", "0.14",
            "--target_quat", "0.923880", "0", "0", "-0.382683"
        )
    }
    "straight" {
        $argsList += @(
            "--obj_pos", "1.40", "0.00", "0.14",
            "--obj_quat", "1", "0", "0", "0",
            "--target_pos", "3.00", "0.00", "0.14",
            "--target_quat", "1", "0", "0", "0"
        )
    }
    "test0" {
        $argsList += @(
            "--motion_folder", $TestDir,
            "--motion_index", "0"
        )
    }
}

if (-not $HighQuality) {
    $argsList += @("--fast_render", "--render_stride", "$RenderStride")
}
if (-not $SyncGen) {
    $argsList += "--async_gen_thread"
}
if ($OnboardDepth) { $argsList += "--onboard_depth_sim" }
if ($Headless)     { $argsList += "--headless" }
if ($Steps -gt 0)  { $argsList += @("--steps", "$Steps") }
if ($RecordMp4 -ne "") { $argsList += @("--record_mp4", $RecordMp4) }

Write-Host "========================================================================"
Write-Host " v3.4b SuperMimic x SUGAR Local Interactive MuJoCo Sim2Sim ($Preset)"
Write-Host "   Space              : Pause / Resume"
Write-Host "   R / Backspace / F8 : Reset episode (or click left-panel Reset button)"
Write-Host "   F9 (or dbl-click green ball/box) : Select Green Target (Floor-Locked!)"
Write-Host "     -> Ctrl + Right-Drag or Arrows : Move Green Target strictly on floor"
Write-Host "     -> Ctrl + Left-Drag            : Rotate Green Target yaw on floor"
Write-Host "   F10 (or dbl-click brown box)     : Select Physical Box (Ctrl+Shift+Right-Drag)"
Write-Host "========================================================================"

Set-Location $FusionRoot
& $Py @argsList
