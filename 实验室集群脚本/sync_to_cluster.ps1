# 本地 -> 集群 代码同步（唯一权威方向：本地是源）
#
# 用法：
#   pwsh 实验室集群脚本/sync_to_cluster.ps1 -DryRun          # 只看会传什么
#   pwsh 实验室集群脚本/sync_to_cluster.ps1                  # 真传 + md5 双向校验
#   pwsh 实验室集群脚本/sync_to_cluster.ps1 -Only web/        # 只传匹配的
#
# 服务器布局（别再搞错）：
#   代码工程 = /home/czy/space_kg     <- pipeline 的 cwd，所有 agent/web/config 在这
#   集群脚本 = /home/czy/             <- check.sh / ollama-ctl*.sh / run_ablation_*.sh 平铺在这
#
# 注意：`实验室集群脚本/` 只推 /home/czy，不再在 space_kg 下留第二份 .sh，
#       免得两份脚本各改各的、跑起来对不上。执行入口就是 ~/xxx.sh。
#
# 铁律：绝不碰服务器上的 config/.env、data/、output/、cache/、logs/
#       传完必做 md5 逐一比对，任何一条对不上就报红并以退出码 1 结束。

param(
    [switch]$DryRun,
    [string[]]$Only = @()
)

# PowerShell 5.1 会把 ssh 写到 stderr 的登录告警（group ID 2003）当成终止错误，
# 这里必须 Continue；真正的失败由末尾的 md5 校验兜底。
$ErrorActionPreference = 'Continue'
$root = Split-Path -Parent $PSScriptRoot
$Host_ = 'czy@223.3.50.9'
$PROJ = '/home/czy/space_kg'
$HOME_ = '/home/czy'

$SSHOPT = @('-o', 'StrictHostKeyChecking=no', '-o', 'ConnectTimeout=25',
            '-o', 'LogLevel=ERROR', '-o', 'ServerAliveInterval=15')
$script:sshOut = @()
function Run-Ssh([string]$cmd) {
    $script:sshOut = & ssh @SSHOPT $Host_ $cmd 2>&1 |
        Where-Object { "$_" -notmatch 'cannot find name for group ID' }
    return $script:sshOut
}
function Run-Scp([string[]]$a) {
    & scp @SSHOPT @a 2>&1 | Where-Object { "$_" -notmatch 'cannot find name for group ID' } | Out-Null
}

# ---------------- 目标 A：代码工程 /home/czy/space_kg ----------------
$CODE_DIRS = @('agent', 'karma', 'scripts', 'src', 'tests', 'web')
$CODE_ROOT = @('pipeline.py', 'run_web.py', 'reasoning_cli.py', 'karma_baseline.py',
               'requirements.txt', 'ruff.toml', 'pyrightconfig.json',
               '平台指南.md', '流程.md', '实验设计.docx')
$CODE_CONF = @('config/pipeline.yaml', 'config/subset100.txt')

$EXCL_DIR = '\\(__pycache__|\.ruff_cache|\.pytest_cache|\.mypy_cache)\\'
$EXCL_EXT = @('.pyc', '.pyo', '.ps1', '.bak', '.bak2', '.log', '.tmp')

$items = New-Object System.Collections.Generic.List[object]

function Add-Item($localPath, $rel, $base) {
    $items.Add([pscustomobject]@{ Local = $localPath; Rel = $rel; Base = $base })
}

foreach ($d in $CODE_DIRS) {
    $full = Join-Path $root $d
    if (-not (Test-Path $full)) { continue }
    Get-ChildItem $full -Recurse -File -Force | ForEach-Object {
        if ($_.FullName -match $EXCL_DIR) { return }
        if ($EXCL_EXT -contains $_.Extension) { return }
        if ($_.Name -eq '.DS_Store') { return }
        $rel = $_.FullName.Substring($root.Length + 1).Replace('\', '/')
        Add-Item $_.FullName $rel $PROJ
    }
}
foreach ($f in ($CODE_ROOT + $CODE_CONF)) {
    $p = Join-Path $root ($f -replace '/', '\')
    if (Test-Path $p) { Add-Item $p $f $PROJ }
    else { Write-Host "! 本地缺失，跳过: $f" -ForegroundColor Yellow }
}

# ---------------- 目标 B：集群脚本平铺在 /home/czy ----------------
Get-ChildItem (Join-Path $root '实验室集群脚本') -File -Force | ForEach-Object {
    if ($EXCL_EXT -contains $_.Extension) { return }
    Add-Item $_.FullName $_.Name $HOME_
}

if ($Only.Count -gt 0) {
    $items = $items | Where-Object { $r = $_.Rel; ($Only | Where-Object { $r -eq $_ -or $r -like "$_*" }).Count -gt 0 }
}
$items = $items | Sort-Object Base, Rel -Unique

Write-Host "清单: $($items.Count) 个文件" -ForegroundColor Cyan
if ($DryRun) {
    $items | Group-Object Base | ForEach-Object {
        Write-Host "`n[$($_.Name)]" -ForegroundColor Magenta
        $_.Group | ForEach-Object { "  {0,-56} {1,7:N1} KB" -f $_.Rel, ((Get-Item $_.Local).Length / 1KB) }
    }
    Write-Host "`n-DryRun，未传输。" -ForegroundColor Yellow
    exit 0
}
if ($items.Count -eq 0) { Write-Host "清单为空，退出。" -ForegroundColor Red; exit 1 }

# ---------------- 本地 md5 ----------------
$md5 = @{}
foreach ($it in $items) { $md5["$($it.Base)/$($it.Rel)"] = (Get-FileHash $it.Local -Algorithm MD5).Hash.ToLower() }

# ---------------- 打包（按 Base 分两个 tar，staging 里就是最终的相对路径）----------------
$tmp = Join-Path $env:TEMP "dsh_sync_$(Get-Random)"
New-Item -ItemType Directory -Force -Path $tmp | Out-Null

foreach ($grp in ($items | Group-Object Base)) {
    $tag = if ($grp.Name -eq $PROJ) { 'proj' } else { 'home' }
    $stage = Join-Path $tmp "stage_$tag"
    New-Item -ItemType Directory -Force -Path $stage | Out-Null
    foreach ($it in $grp.Group) {
        $dst = Join-Path $stage ($it.Rel -replace '/', '\')
        New-Item -ItemType Directory -Force -Path (Split-Path -Parent $dst) | Out-Null
        Copy-Item $it.Local $dst -Force
    }
    $tgz = Join-Path $tmp "$tag.tar.gz"
    & tar -czf $tgz -C $stage . 2>&1 | Out-Null
    $mb = [Math]::Round((Get-Item $tgz).Length / 1MB, 2)
    Write-Host "打包 [$($grp.Name)] $($grp.Count) 文件 / $mb MB" -ForegroundColor Cyan

    Run-Scp @($tgz, "${Host_}:$HOME_/.dsh_sync_$tag.tar.gz")
    $base = $grp.Name
    $cmd = "set -e; mkdir -p '$base'; cd '$base'; tar -xzf $HOME_/.dsh_sync_$tag.tar.gz; rm -f $HOME_/.dsh_sync_$tag.tar.gz"
    $r = Run-Ssh $cmd
    if ($LASTEXITCODE -ne 0) { Write-Host "❌ 解包失败 [$base]"; $r | ForEach-Object { Write-Host "   $_" }; exit 1 }
}
Remove-Item $tmp -Recurse -Force -ErrorAction SilentlyContinue

# 修 CRLF + 加执行位（只动本次推上去的 .sh）
$shList = ($items | Where-Object { $_.Rel -like '*.sh' } | ForEach-Object { "'$($_.Base)/$($_.Rel)'" }) -join ' '
if ($shList) {
    Run-Ssh "for s in $shList; do sed -i 's/\r`$//' `"`$s`"; chmod +x `"`$s`"; done; true" | Out-Null
}
Write-Host "已解包 + 修 CRLF + chmod +x" -ForegroundColor Green

# ---------------- md5 双向校验 ----------------
$man = Join-Path $env:TEMP 'dsh_sync_manifest.txt'
$lines = $items | ForEach-Object { "$($md5["$($_.Base)/$($_.Rel)"])  $($_.Base)/$($_.Rel)" }
[System.IO.File]::WriteAllText($man, ($lines -join "`n") + "`n", (New-Object System.Text.UTF8Encoding($false)))
Run-Scp @($man, "${Host_}:$HOME_/.dsh_sync_manifest")
Remove-Item $man -Force -ErrorAction SilentlyContinue

$verify = @'
total=0; bad=0; miss=0
while IFS= read -r line; do
  [ -z "$line" ] && continue
  h=${line%% *}; p=${line#*  }
  total=$((total+1))
  if [ ! -f "$p" ]; then echo "MISSING  $p"; miss=$((miss+1)); continue; fi
  a=$(md5sum -- "$p" 2>/dev/null | cut -d' ' -f1)
  if [ "$a" != "$h" ]; then echo "DIFF     $p"; bad=$((bad+1)); fi
done < "$HOME/.dsh_sync_manifest"
rm -f "$HOME/.dsh_sync_manifest"
echo "SUMMARY total=$total ok=$((total-bad-miss)) diff=$bad missing=$miss"
'@
$vf = Join-Path $env:TEMP 'dsh_verify.sh'
[System.IO.File]::WriteAllText($vf, ($verify -replace "`r`n", "`n"), (New-Object System.Text.UTF8Encoding($false)))
Run-Scp @($vf, "${Host_}:$HOME_/.dsh_verify.sh")
Remove-Item $vf -Force -ErrorAction SilentlyContinue

$out = Run-Ssh "bash $HOME_/.dsh_verify.sh; rm -f $HOME_/.dsh_verify.sh"
$out | ForEach-Object { Write-Host "  $_" }
$summary = ($out | Where-Object { "$_" -match '^SUMMARY' }) -join ''

if ($summary -match 'diff=0 missing=0') {
    Write-Host "`n✅ 同步完成，md5 全部一致（$($items.Count) 个文件）" -ForegroundColor Green
    exit 0
} else {
    Write-Host "`n❌ 校验未通过: $summary" -ForegroundColor Red
    exit 1
}
