[CmdletBinding()]
param(
    [ValidateSet('Status','Sync','Logs','RunScript','Shell','Balance','BuildDataset','Launch','Pull')]
    [string]$Mode = 'Status',
    [string]$ScriptPath,
    [string]$RemoteLog,
    [int]$Tail = 80,
    [string]$StageName = 'smoke',
    [string]$SessionName = 'sugar-fusion-smoke',
    [string]$RemoteCommand,
    [ValidateRange(0,15)]
    [int]$Gpu = 4,
    [string]$RemotePath,
    [string]$LocalDir = '.'
)

$ErrorActionPreference = 'Stop'
$hostAlias = 'xiaoji-server'
$labAddress = '172.17.27.172'
$sugarRoot = '/home/xiaoji/users/test/SUGAR'
$repoDir = "$sugarRoot/fusion"
$sshExe = (Get-Command ssh.exe).Source
$scpExe = (Get-Command scp.exe).Source

$sourceIp = Find-NetRoute -RemoteIPAddress $labAddress |
    Where-Object { $_.IPAddress } |
    Select-Object -First 1 -ExpandProperty IPAddress
if (-not $sourceIp) { throw "No route to $labAddress. Check lab network or VPN." }

$sshOptions = @('-4','-b',$sourceIp,'-o','BatchMode=yes','-o','ConnectTimeout=15',
    '-o','ServerAliveInterval=15','-o','ServerAliveCountMax=3')

if ($Mode -eq 'Pull') {
    if (-not $RemotePath) { throw 'Pull requires -RemotePath' }
    New-Item -ItemType Directory -Force -Path $LocalDir | Out-Null
    $scpOptions = @('-o','BatchMode=yes','-o','ConnectTimeout=15','-o',"BindAddress=$sourceIp")
    & $scpExe @scpOptions "${hostAlias}:${RemotePath}" $LocalDir
    exit $LASTEXITCODE
}

if ($Mode -in 'Shell','Balance','BuildDataset','Launch') {
    $command = switch ($Mode) {
        'Shell'        { "cd '$repoDir' && exec bash -i" }
        'Balance'      { "cd '$sugarRoot' && exec trainreg balance" }
        'BuildDataset' { "cd '$repoDir' && bash scripts/server/build_dataset.sh 2>&1 | tee '$sugarRoot/logs/build_dataset.log'; echo 'Press Enter to close or stay in shell...'; exec bash -i" }
        'Launch'       {
            if (-not $RemoteCommand) { throw 'Launch requires -RemoteCommand' }
            "cd '$repoDir' && exec bash scripts/server/launch_trainreg_stage.sh $Gpu '$StageName' '$SessionName' -- $RemoteCommand"
        }
    }
    $title = "SUGAR-Fusion $Mode ($StageName GPU$Gpu)"
    $template = @'
$Host.UI.RawUI.WindowTitle = '{0}'
& '{1}' -4 -tt -b '{2}' -o BatchMode=yes -o ConnectTimeout=15 -o ServerAliveInterval=15 '{3}' "{4}"
Write-Host "SSH exit code $LASTEXITCODE"
'@
    $interactive = $template -f $title, $sshExe.Replace("'", "''"), $sourceIp, $hostAlias, $command.Replace('"', '\"')
    $encoded = [Convert]::ToBase64String([Text.Encoding]::Unicode.GetBytes($interactive))
    $terminal = (Get-Command wt.exe).Source
    Start-Process -FilePath $terminal -ArgumentList @(
        '-w','new','new-tab','--title',('"' + $title + '"'),'powershell.exe',
        '-NoLogo','-NoProfile','-NoExit','-EncodedCommand',$encoded
    ) -WindowStyle Normal
    Write-Host "[Opened Windows Terminal] $title"
    return
}

$body = switch ($Mode) {
    'Status' {
        @'
date '+%Y-%m-%d %H:%M:%S %z'
echo "=== Repo ==="
if [ -d '__REPO_DIR__/.git' ]; then
    git -C '__REPO_DIR__' log -1 --format='%h %ci %s'
    git -C '__REPO_DIR__' status --short
else
    echo 'Repo not cloned yet.'
fi
echo "=== Env & Data ==="
if [ -x '__SUGAR_ROOT__/runtime/env/bin/python' ]; then
    '__SUGAR_ROOT__/runtime/env/bin/python' --version
else
    echo 'runtime/env not installed yet.'
fi
if [ -d '__REPO_DIR__/data/OmniCarryBox' ]; then
    echo "OmniCarryBox clips: $(find '__REPO_DIR__/data/OmniCarryBox' -maxdepth 1 -type d -name 'data_*' | wc -l)"
else
    echo 'OmniCarryBox not built yet.'
fi
echo "=== Disk ==="
df -h '__SUGAR_ROOT__' /tmp
echo "=== GPUs ==="
nvidia-smi --query-gpu=index,name,memory.total,memory.free,utilization.gpu --format=csv,noheader
echo "=== Active sugar-fusion tmux sessions ==="
tmux list-sessions 2>/dev/null | grep -i 'sugar-fusion' || echo '(none)'
'@.Replace('__SUGAR_ROOT__', $sugarRoot).Replace('__REPO_DIR__', $repoDir)
    }
    'Sync' {
        @'
cd '__REPO_DIR__'
git -c http.version=HTTP/1.1 fetch origin
git -c http.version=HTTP/1.1 pull --ff-only origin v2-speed-opt
git log -1 --oneline
'@.Replace('__REPO_DIR__', $repoDir)
    }
    'Logs' {
        if ($RemoteLog) {
            "tail -n $Tail '$RemoteLog'"
        } else {
            @'
latest=$(ls -1dt '__SUGAR_ROOT__'/logs/*/run.log 2>/dev/null | head -n 1 || true)
if [ -n "$latest" ]; then
    echo "=== $latest ==="
    tail -n __TAIL__ "$latest"
    rc_file="$(dirname "$latest")/exit_code"
    [ -f "$rc_file" ] && echo "=== exit_code: $(cat "$rc_file") ==="
else
    echo 'No run logs found yet.'
fi
'@.Replace('__SUGAR_ROOT__', $sugarRoot).Replace('__TAIL__', "$Tail")
        }
    }
    'RunScript' {
        if (-not $ScriptPath) { throw 'RunScript requires -ScriptPath' }
        Get-Content -Raw -Encoding utf8 -LiteralPath $ScriptPath
    }
}

$payload = @('set -euo pipefail', $body) -join [Environment]::NewLine
$OutputEncoding = [Text.UTF8Encoding]::new($false)
$payload | & $sshExe @sshOptions $hostAlias "tr -d '\r' | bash -s"
exit $LASTEXITCODE
