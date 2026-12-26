param(
    [ValidateSet("rot90", "behind150", "side90", "rot180", "turnL45", "turnR45", "straight")]
    [string]$Preset = "rot90",
    [int]$Seed = 0,
    [switch]$PullLatest,
    [switch]$OnboardDepth,
    [double]$DepthNoiseScale = 1.0,
    [switch]$Clutter,
    [switch]$NoRgbPrior,
    [switch]$No4SidePickup,
    [switch]$HighQuality,
    [switch]$SyncGen,
    [int]$DdimSteps = 4,
    [int]$CrossfadeSteps = 8,
    [int]$GeneratorInterval = 24,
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

$CkptDir     = Join-Path $FusionRoot "outputs\CarryBox_sm_v3_5_omni\ckpts"
$TrackerCkpt = Join-Path $CkptDir "tracker.pt"
$GenC2Ori    = Join-Path $CkptDir "generator_54d_v3_5b_c2ori.ckpt"
$GenYawFree  = Join-Path $CkptDir "generator_48d_v3_5_omni.ckpt"
$SourceMeta  = Join-Path $CkptDir "generator_source.txt"

if ($PullLatest) {
    New-Item -ItemType Directory -Force -Path $CkptDir | Out-Null
    Write-Host "[v3.5] Pulling latest checkpoints from xiaoji-server (read-only)..."
    $remoteC2Ori   = "/home/xiaoji/users/test/SUGAR/fusion/outputs/CarryBox_sm_v3_5_omni/ckpts/generator_54d_v3_5b_c2ori.ckpt"
    $remoteC2Log   = "/home/xiaoji/users/test/SUGAR/fusion/outputs/CarryBox_sm_v3_5_omni/logs/generator_54d_v3_5b_c2ori/checkpoints"
    $remoteYawFree = "/home/xiaoji/users/test/SUGAR/fusion/outputs/CarryBox_sm_v3_5_omni/ckpts/generator_48d_v3_5_omni.ckpt"
    $remoteBest = (ssh xiaoji-server "if [ -f '$remoteC2Ori' ]; then echo '$remoteC2Ori'; elif ls $remoteC2Log/epoch=*.ckpt >/dev/null 2>&1; then ls -t $remoteC2Log/epoch=*.ckpt | head -n 1; elif [ -f '$remoteYawFree' ]; then echo '$remoteYawFree'; fi").Trim()
    if (-not $remoteBest) {
        throw "Could not locate any v3.5/v3.5b generator checkpoint on xiaoji-server."
    }
    if (-not (Test-Path $TrackerCkpt)) {
        scp "xiaoji-server:/home/xiaoji/users/test/SUGAR/fusion/outputs/CarryBox_sm_v3_5_omni/ckpts/tracker.pt" $TrackerCkpt
        if ($LASTEXITCODE -ne 0) { throw "Failed to download tracker.pt" }
    }
    $dstGen = if ($remoteBest -like "*v3_5b_c2ori*") { $GenC2Ori } else { $GenYawFree }
    scp "xiaoji-server:$remoteBest" $dstGen
    if ($LASTEXITCODE -ne 0) { throw "Failed to download $remoteBest" }
    $srcTag = Split-Path -Leaf $remoteBest
    Set-Content -Path $SourceMeta -Value $srcTag -Encoding UTF8
    Write-Host "[v3.5] Updated local generator checkpoint -> $dstGen (from $srcTag)"
}

$GenCkpt = if (Test-Path $GenC2Ori) { $GenC2Ori } else { $GenYawFree }

if (-not (Test-Path $TrackerCkpt)) {
    throw "Missing v3.5 tracker checkpoint: $TrackerCkpt (rerun with -PullLatest to download)"
}
if (-not (Test-Path $GenCkpt)) {
    throw "Missing v3.5 generator checkpoint: $GenCkpt (rerun with -PullLatest to download)"
}

$genTag = if (Test-Path $SourceMeta) { (Get-Content $SourceMeta -Raw).Trim() } else { Split-Path -Leaf $GenCkpt }

$ompThreads = if ($OnboardDepth) { "2" } else { "4" }
$env:OMP_NUM_THREADS = $ompThreads
$env:MKL_NUM_THREADS = $ompThreads
$env:KMP_BLOCKTIME   = "0"

$argsList = @(
    (Join-Path $FusionRoot "scripts\sim2sim\run_sim2sim.py"),
    "--task", "CarryBox",
    "--mode", "autonomous",
    "--tracker_ckpt", $TrackerCkpt,
    "--generator_ckpt", $GenCkpt,
    "--descriptions_dir", (Join-Path $FusionRoot "descriptions"),
    "--crossfade_steps", "$CrossfadeSteps",
    "--generator_interval", "$GeneratorInterval",
    "--seed", "$Seed",
    "--device", "cpu"
)

switch ($Preset) {
    "rot90" {
        # Box shifted left (+0.45m) and rotated +90 deg sideways -> showcases C2 + walk-around
        $argsList += @(
            "--obj_pos", "1.30", "0.45", "0.14",
            "--obj_quat", "0.707107", "0", "0", "0.707107",
            "--target_pos", "2.45", "0.35", "0.14",
            "--target_quat", "1", "0", "0", "0"
        )
    }
    "behind150" {
        # Box 1.53m behind-left of robot (148 deg) + 45 deg yaw -> showcases 180-deg pivot turn-around
        $argsList += @(
            "--obj_pos", "-1.30", "0.80", "0.14",
            "--obj_quat", "0.923880", "0", "0", "0.382683",
            "--target_pos", "1.80", "0.00", "0.14",
            "--target_quat", "1", "0", "0", "0"
        )
    }
    "side90" {
        # Box 1.40m to robot's right (-86 deg) + -60 deg yaw -> showcases side-quadrant fetch
        $argsList += @(
            "--obj_pos", "0.10", "-1.40", "0.14",
            "--obj_quat", "0.866025", "0", "0", "-0.500000",
            "--target_pos", "1.80", "-0.40", "0.14",
            "--target_quat", "1", "0", "0", "0"
        )
    }
    "rot180" {
        # Box shifted right (-0.45m) and flipped 180 deg -> showcases exact C2 symmetry
        $argsList += @(
            "--obj_pos", "1.30", "-0.45", "0.14",
            "--obj_quat", "0", "0", "0", "1",
            "--target_pos", "2.45", "-0.35", "0.14",
            "--target_quat", "1", "0", "0", "0"
        )
    }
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
}

if (-not $HighQuality) {
    $argsList += @("--fast_render", "--render_stride", "$RenderStride")
}
if (-not $SyncGen) {
    $argsList += "--async_gen_thread"
}
if ($DdimSteps -gt 0) {
    $argsList += @("--ddim_steps", "$DdimSteps")
}
if ($OnboardDepth)  { $argsList += @("--onboard_depth_sim", "--cam_delay_steps", "1", "--depth_noise_scale", "$DepthNoiseScale") }
if ($Clutter)       { $argsList += "--clutter_sim" }
if ($NoRgbPrior)    { $argsList += "--no_rgb_prior" }
if ($No4SidePickup) { $argsList += "--no_canonicalize_box_c4" }
if ($Headless)      { $argsList += "--headless" }
if ($Steps -gt 0)  { $argsList += @("--steps", "$Steps") }
if ($RecordMp4 -ne "") { $argsList += @("--record_mp4", $RecordMp4) }

$percStr = if ($OnboardDepth) { "Gemini 335 D2C RGB+Depth (Noise=${DepthNoiseScale}x$(if ($Clutter) {', Clutter=ON'} else {''})) + Flying-Pixel Filter + Palm FK + 10Hz LIO" } else { "Ground-Truth (add -OnboardDepth [-Clutter] for Gemini 335 RGB-D + stereo noise)" }
$graspStr = if ($No4SidePickup) { "2-Side C2 Narrow-Face Only" } else { "All-Direction 4-Side Pickup + 360-deg C2 Pose Alignment" }
Write-Host "========================================================================"
Write-Host " v3.5 Omni SuperMimic x SUGAR Local Interactive MuJoCo Sim2Sim ($Preset)"
Write-Host "   Generator ckpt     : $genTag (DDIM-$DdimSteps, $(if ($SyncGen) {'Sync'} else {'Async'}))"
Write-Host "   Perception mode    : $percStr"
Write-Host "   Pickup & Alignment : $graspStr"
Write-Host "   Space              : Pause / Resume"
Write-Host "   R / Backspace / F8 : Reset episode (or click left-panel Reset button)"
Write-Host "   F9 (or dbl-click green ball/box) : Select Green Target (Floor-Locked!)"
Write-Host "   F10 (or dbl-click brown box)     : Select Physical Box (Upright Floor-Slide!)"
Write-Host "     -> Ctrl + Right-Drag or Arrows : Slide selected item strictly on floor"
Write-Host "     -> Ctrl + Left-Drag            : Rotate yaw on floor (360-deg supported!)"
Write-Host "   Tip: Add -PullLatest to sync latest v3.5b C2-Ori weights from server!"
Write-Host "========================================================================"

Set-Location $FusionRoot
& $Py @argsList
