[CmdletBinding()]
param(
    # 原始场景目录：需含 Image\L、Image\R、*_CameraPos_C2E.txt、*_pos.txt、*_pos_ENH.txt、ResultOut\*.las
    [Parameter(Mandatory)][string]$Scene,
    # 相机标定 JSON；不给则从场景里的 *.pro 自动解析并导出到 <Out>\logs\calib.json
    [string]$Calib,
    # 输出根目录，默认在原始场景旁边新建 <场景名>-pipeline
    [string]$Out,
    [int]$Iter = 0,
    [int]$MaxCap = 0,
    [double]$TexelSize = 0,
    [switch]$SkipMesh,
    [switch]$DryRun
)
# 一键流水线：gs_pre run -> gs_train --headless -> gs_train mesh
$ErrorActionPreference = 'Stop'

$sdk = $PSScriptRoot
$pre = Join-Path $sdk 'runtime\preprocess\gs_pre.exe'
$trn = Join-Path $sdk 'runtime\trainer\bin\gs_train.exe'
foreach ($exe in @($pre, $trn)) {
    if (-not (Test-Path -LiteralPath $exe -PathType Leaf)) { throw "找不到可执行文件：$exe" }
}

$sceneDir = (Resolve-Path -LiteralPath $Scene).Path.TrimEnd('\')
$name = Split-Path -Leaf $sceneDir
if (-not $Out) { $Out = Join-Path (Split-Path -Parent $sceneDir) "$name-pipeline" }
$outDir = $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($Out).TrimEnd('\')

function Find-One([string]$Root, [string]$Filter) {
    $items = @(Get-ChildItem -LiteralPath $Root -Filter $Filter -File -ErrorAction SilentlyContinue)
    if ($items.Count -ne 1) { throw "在 $Root 下找到 $($items.Count) 个 $Filter，需要恰好 1 个" }
    $items[0].FullName
}

# .pro 是 JSON：cameraDevices.devices[] 里 deviceId 为 camera_L / camera_R 的两台相机
function Read-CalibFromPro([string]$ProPath) {
    $pro = Get-Content -Raw -Encoding UTF8 -LiteralPath $ProPath | ConvertFrom-Json
    $devices = @($pro.cameraDevices.devices)
    if (-not $devices.Count) { throw "标定文件里没有 cameraDevices.devices：$ProPath" }
    $calib = [ordered]@{}
    foreach ($slot in @(@('left', 'camera_L'), @('right', 'camera_R'))) {
        $device = $devices | Where-Object deviceId -eq $slot[1] | Select-Object -First 1
        if (-not $device) { throw "标定文件缺少 $($slot[1])：$ProPath" }
        $basic = $device.dataBasicParams
        $sensor = $device.dataSensorParams
        $calib[$slot[0]] = [ordered]@{
            photo_width  = [int]$basic.photoWidth
            photo_height = [int]$basic.photoHeight
            pixel_size   = [double]$basic.pixelSize
            focal_length = [double]$basic.focalLength
            principal_x  = [double]$sensor.principalX
            principal_y  = [double]$sensor.principalY
            k1           = [double]$sensor.k1
            k2           = [double]$sensor.k2
            k3           = [double]$sensor.k3
            p3           = [double]$sensor.p3
        }
    }
    [pscustomobject]$calib
}

if ($Calib) {
    $calibPath = (Resolve-Path -LiteralPath $Calib).Path
} else {
    $proPath = Find-One $sceneDir '*.pro'
    $calibPath = Join-Path $outDir 'logs\calib.json'
}
# 照片布局有两种：Image\L + Image\R 两个目录，或 Image 下按文件名 -L/-R 平铺
$imageRoot = Join-Path $sceneDir 'Image'
if (-not (Test-Path -LiteralPath $imageRoot -PathType Container)) { throw "原始场景缺少目录：$imageRoot" }
$lensL = Join-Path $imageRoot 'L'
$lensR = Join-Path $imageRoot 'R'
if ((Test-Path -LiteralPath $lensL -PathType Container) -and (Test-Path -LiteralPath $lensR -PathType Container)) {
    $imageDirs = @($lensL, $lensR)
} else {
    $flat = @(Get-ChildItem -LiteralPath $imageRoot -File -Filter '*.JPG' |
        Where-Object { $_.Name -like '*-L.JPG' -or $_.Name -like '*-R.JPG' })
    if (-not $flat.Count) { throw "Image 下既没有 L/R 子目录，也没有 *-L.JPG/-R.JPG 平铺照片：$imageRoot" }
    $imageDirs = @($imageRoot)
}
$cameraPos = Find-One $sceneDir '*_CameraPos_C2E.txt'
$pos = Find-One $sceneDir '*_pos.txt'
$posEnh = Find-One $sceneDir '*_pos_ENH.txt'
# 点云可能在 ResultOut 子目录，也可能直接放在场景根目录
$resultOut = Join-Path $sceneDir 'ResultOut'
$las = if (Test-Path -LiteralPath $resultOut -PathType Container) { Find-One $resultOut '*.las' }
       else { Find-One $sceneDir '*.las' }

$preOut = Join-Path $outDir 'pre'
$trainOut = Join-Path $outDir 'train'
$meshOut = Join-Path $outDir 'mesh'
$osgbOut = Join-Path $outDir 'osgb'
$logOut = Join-Path $outDir 'logs'

$preArgs = @('run', '--camera-calib', $calibPath)
foreach ($dir in $imageDirs) { $preArgs += @('--images', $dir) }
$preArgs += @(
    '--camera-pos', $cameraPos,
    '--pos', $pos, '--pos-enh', $posEnh,
    '--las', $las,
    '--output', $preOut,
    '--progress-file', (Join-Path $logOut 'pre.jsonl'))
$trainArgs = @('--headless',
    '--data-path', $preOut,
    '--output-path', $trainOut,
    '--export', 'ply,sog',
    '--progress-file', (Join-Path $logOut 'train.jsonl'))
if ($Iter -gt 0) { $trainArgs += @('--iter', "$Iter") }
if ($MaxCap -gt 0) { $trainArgs += @('--max-cap', "$MaxCap") }

if ($DryRun) {
    "SDK    : $sdk"
    "场景   : $sceneDir"
    "输出   : $outDir"
    if ($Calib) { "标定   : $calibPath" } else { "标定   : 由 $proPath 解析 -> $calibPath" }
    "`n[1/3] 预处理：`n  $pre " + ($preArgs -join ' ')
    "`n[2/3] 训练：`n  $trn " + ($trainArgs -join ' ')
    "`n[3/3] mesh：`n  $trn mesh <splat_*.ply> -d $preOut -o $meshOut\mesh.ply --osgb $osgbOut --progress-file $logOut\mesh.jsonl"
    return
}

if (Test-Path -LiteralPath $outDir) { throw "输出目录已存在，请换 -Out 或先移走：$outDir" }
# 预处理和训练都要求各自的输出目录不存在，只建根目录与日志目录
New-Item -ItemType Directory -Path $outDir, $logOut -Force | Out-Null
"SDK    : $sdk"
"场景   : $sceneDir"
"输出   : $outDir"
if (-not $Calib) {
    Read-CalibFromPro $proPath | ConvertTo-Json -Depth 4 |
        Set-Content -LiteralPath $calibPath -Encoding UTF8
    "标定   : 由 $(Split-Path -Leaf $proPath) 导出 -> $calibPath"
}

$sw = [Diagnostics.Stopwatch]::StartNew()
"[1/3] 预处理 -> $preOut"
& $pre @preArgs
if ($LASTEXITCODE) { throw "预处理失败 (exit $LASTEXITCODE)，日志 $logOut\pre.jsonl" }
"    完成 {0:N1} 分钟" -f $sw.Elapsed.TotalMinutes

$sw.Restart()
"[2/3] 训练 -> $trainOut"
& $trn @trainArgs
if ($LASTEXITCODE) { throw "训练失败 (exit $LASTEXITCODE)，日志 $logOut\train.jsonl" }
"    完成 {0:N1} 分钟" -f $sw.Elapsed.TotalMinutes

$splat = @(Get-ChildItem -LiteralPath $trainOut -Filter 'splat_*.ply' -File | Sort-Object Name -Descending)
if (-not $splat) { throw "训练输出里没有 splat_*.ply：$trainOut" }
$splatPath = $splat[0].FullName
"    模型 $splatPath ({0:N1} MB)" -f ($splat[0].Length / 1MB)

$sw.Restart()
if ($SkipMesh) {
    "[3/3] 跳过 mesh"
} else {
    $meshPly = Join-Path $meshOut 'mesh.ply'
    $meshArgs = @('mesh', $splatPath,
        '-d', $preOut,
        '-o', $meshPly,
        '--osgb', $osgbOut,
        '--progress-file', (Join-Path $logOut 'mesh.jsonl'))
    if ($TexelSize -gt 0) { $meshArgs += @('--texel-size', "$TexelSize") }
    "[3/3] mesh -> $osgbOut"
    & $trn @meshArgs
    if ($LASTEXITCODE) { throw "mesh 失败 (exit $LASTEXITCODE)，日志 $logOut\mesh.jsonl" }
    "    完成 {0:N1} 分钟" -f $sw.Elapsed.TotalMinutes
    # 网格 PLY 只是训练器的中间产物，最终交付只有 OSGB
    if (Test-Path -LiteralPath $meshPly) { Remove-Item -LiteralPath $meshPly -Recurse -Force }
    if (Test-Path -LiteralPath $meshOut) { Remove-Item -LiteralPath $meshOut -Recurse -Force }
}

"`n产物"
foreach ($item in @(
        @('数据集', $preOut), @('训练', $trainOut), @('OSGB', $osgbOut))) {
    $path = $item[1]
    if (-not (Test-Path -LiteralPath $path)) { continue }
    if (Test-Path -LiteralPath $path -PathType Container) {
        $files = Get-ChildItem -LiteralPath $path -Recurse -File
        "  {0,-6} {1}  ({2} 个文件 / {3:N1} MB)" -f $item[0], $path, $files.Count, (($files | Measure-Object Length -Sum).Sum / 1MB)
    } else {
        "  {0,-6} {1}  ({2:N1} MB)" -f $item[0], $path, ((Get-Item -LiteralPath $path).Length / 1MB)
    }
}
