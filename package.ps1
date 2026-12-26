[CmdletBinding()]
param(
    [string]$Models,
    [string]$Output,
    [string]$Image,
    [string]$Preprocess,
    [string]$Trainer,
    [ValidatePattern('\A[0-9]+\.[0-9]+\.[0-9]+(?:-rc\.[1-9][0-9]*)?\z')]
    [string]$SdkVersion,
    [switch]$Delivery,
    [switch]$AllowDirty
)
$ErrorActionPreference = 'Stop'
$tools = Join-Path $PSScriptRoot 'tools\windows'
if (-not $AllowDirty) {
    $dirtyStatus = & git -C $PSScriptRoot status --porcelain -- src sdk cmake dependencies configs docs tools CMakeLists.txt CMakePresets.json package.ps1 run.ps1
    if ($LASTEXITCODE) { throw 'Cannot verify the source revision for delivery.' }
    if ($dirtyStatus) { throw 'Commit or clean uncommitted/untracked source changes and rerun package.ps1.' }
}
if ($Preprocess -or $Trainer -or $SdkVersion) {
    if (-not ($Preprocess -and $Trainer -and $SdkVersion) -or $Models) {
        throw 'SDK packaging requires -Preprocess, -Trainer and -SdkVersion, without -Models.'
    }
    & (Join-Path $tools 'build.ps1') -Delivery:$Delivery | Out-Host
    & (Join-Path $tools 'package-sdk.ps1') -Preprocess $Preprocess -Trainer $Trainer `
        -SdkVersion $SdkVersion -Output $Output -Image $Image -Delivery:$Delivery -AllowDirty:$AllowDirty
    return
}
& (Join-Path $tools 'build.ps1') -Delivery:$Delivery | Out-Host
$program = if ($Delivery) {
    Join-Path $PSScriptRoot 'build\ninja-delivery\bin\gs_pre.exe'
} else {
    Join-Path $PSScriptRoot 'build\ninja\bin\geosunpre.exe'
}
if (-not (Test-Path -LiteralPath $program -PathType Leaf)) {
    throw "Preprocess executable not found: $program"
}
if ($Delivery) {
    $cmakeText = Get-Content -Raw -Encoding UTF8 -LiteralPath (Join-Path $PSScriptRoot 'CMakeLists.txt')
    if ($cmakeText -notmatch 'project\s*\(\s*GeosunPre\s+VERSION\s+([0-9]+\.[0-9]+\.[0-9]+)') {
        throw 'Cannot parse project(GeosunPre VERSION ...) from CMakeLists.txt.'
    }
    $preVersion = $Matches[1]
    $info = [pscustomobject]@{
        version = $preVersion
        revision = 'delivery'
        built_utc = [DateTime]::UtcNow.ToString('yyyy-MM-ddTHH:mm:ssZ')
    }
} else {
    $infoJson = & $program info
    if ($LASTEXITCODE) { throw 'geosunpre.exe info failed.' }
    $info = ($infoJson -join "`n") | ConvertFrom-Json
    # A delivery must be reproducible from a commit.
    if (-not $AllowDirty -and ($info.revision -like '*-dirty' -or $info.revision -eq 'unknown')) {
        throw "Executable was built from uncommitted sources ($($info.revision)). Commit your changes and rerun package.ps1."
    }
}
if (-not $Models) {
    $localModels = Join-Path $PSScriptRoot 'models'
    $localManifest = Join-Path $localModels 'manifest.json'
    if (-not (Test-Path -LiteralPath $localManifest -PathType Leaf)) {
        throw 'Run .\run.ps1 prepare-models first so delivery can reuse the ONNX graphs.'
    }
    # Keep a separate delivery model directory for each set of local models and export recipe.
    $recipePaths = @('prepare.py', 'networks.py', 'ssnet.py', 'resources.py', 'requirements.txt') |
        ForEach-Object { Join-Path $PSScriptRoot "tools\models\$_" }
    $combined = ((@($localManifest) + $recipePaths) |
        ForEach-Object { (Get-FileHash -LiteralPath $_ -Algorithm SHA256).Hash.ToLowerInvariant() }) -join ''
    $sha256 = [Security.Cryptography.SHA256]::Create()
    try {
        $key = [BitConverter]::ToString($sha256.ComputeHash([Text.Encoding]::ASCII.GetBytes($combined))).Replace('-', '').ToLowerInvariant()
    } finally {
        $sha256.Dispose()
    }
    $Models = Join-Path $PSScriptRoot ".cache\delivery-models\$key"
    if (-not (Test-Path -LiteralPath (Join-Path $Models 'manifest.json') -PathType Leaf)) {
        & (Join-Path $tools 'prepare-models.ps1') -Models $Models -OnnxFrom $localModels -HardwareCompatibility ampere_plus
    }
}
$Models = $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($Models).TrimEnd([char[]]'\/')
$manifestPath = Join-Path $Models 'manifest.json'
if (-not (Test-Path -LiteralPath $manifestPath -PathType Leaf)) { throw "Model package has no manifest: $Models" }
$manifest = Get-Content -Raw -Encoding UTF8 -LiteralPath $manifestPath | ConvertFrom-Json
$hardware = $manifest.hardware_compatibility
if ($hardware -ne 'ampere_plus') { throw "Delivery requires ampere_plus models: $Models" }
if (-not $Output) {
    $Output = if ($Delivery) {
        Join-Path $PSScriptRoot "packages\GeosunPre-$($info.version)-delivery-$hardware"
    } else {
        Join-Path $PSScriptRoot "packages\GeosunPre-$($info.version)-$($info.revision)-$hardware"
    }
}
$destination = $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($Output).TrimEnd([char[]]'\/')
if (Test-Path -LiteralPath $destination) { throw 'Output already exists. Choose a new -Output directory.' }
if (-not $Image) {
    $bundleImages = @(Get-ChildItem -LiteralPath (Join-Path $PSScriptRoot 'packages') -Directory -Filter 'onnx-bundle*' -ErrorAction SilentlyContinue |
        Sort-Object LastWriteTimeUtc -Descending |
        ForEach-Object { Join-Path $_.FullName 'images\A.jpg' })
    $Image = @($bundleImages +
        (Join-Path $PSScriptRoot '.cache\model-prepare\source\LoMa-8fb59c458f2a2ef44314f462467b229c27786bf0\assets\0015_A.jpg')) |
        Where-Object { Test-Path -LiteralPath $_ -PathType Leaf } | Select-Object -First 1
}
if (-not $Image -or -not (Test-Path -LiteralPath $Image -PathType Leaf)) { throw 'Specify -Image with a real photograph for model verification.' }
$pending = $destination + '.pending'
if (Test-Path -LiteralPath $pending) { throw 'Unfinished package exists. Choose a new -Output directory or move it aside.' }
New-Item -ItemType Directory -Path $pending | Out-Null

Copy-Item -LiteralPath $program -Destination $pending
Get-ChildItem -LiteralPath (Split-Path $program) -Filter '*.dll' | Copy-Item -Destination $pending

$modelOutput = Join-Path $pending 'models'
New-Item -ItemType Directory -Path $modelOutput | Out-Null
Copy-Item -LiteralPath (Join-Path $Models 'runtime') -Destination $modelOutput -Recurse

if ($Delivery) {
    $enginesOut = Join-Path $modelOutput 'engines'
    New-Item -ItemType Directory -Path $enginesOut | Out-Null
    $engineMap = [ordered]@{
        detector   = 'm0.bin'
        descriptor = 'm1.bin'
        matcher    = 'm2.bin'
        grounding  = 'm3.bin'
        geometry   = 'm4.bin'
    }
    foreach ($slot in $engineMap.Keys) {
        $srcEngine = Join-Path (Join-Path $Models 'engines') "$slot.engine"
        if (-not (Test-Path -LiteralPath $srcEngine -PathType Leaf)) {
            throw "Missing model engine: $srcEngine"
        }
        Copy-Item -LiteralPath $srcEngine -Destination (Join-Path $enginesOut $engineMap[$slot])
    }

    $sanitized = Get-Content -Raw -Encoding UTF8 -LiteralPath $manifestPath | ConvertFrom-Json
    foreach ($stripKey in @('geometry_source', 'grounding_source', 'gpu', 'tensorrt')) {
        if ($null -ne $sanitized.PSObject.Properties[$stripKey]) {
            $sanitized.PSObject.Properties.Remove($stripKey)
        }
    }
    $indexJsonBytes = [Text.Encoding]::UTF8.GetBytes(($sanitized | ConvertTo-Json -Depth 16 -Compress))
    if (-not ('GsModelIndexWriter' -as [type])) {
        Add-Type -TypeDefinition @'
using System;
using System.IO;
public static class GsModelIndexWriter {
    public static void Write(string path, byte[] jsonBytes) {
        byte[] key = new byte[16] { 0x47,0x91,0x2c,0xd4,0x83,0x1e,0xa9,0x55,0x72,0xf0,0x3b,0x68,0xc6,0x0a,0xe2,0x9d };
        int n = jsonBytes.Length;
        byte[] buf = new byte[12 + n + 8];
        BitConverter.GetBytes((uint)0x314D5347u).CopyTo(buf, 0);
        BitConverter.GetBytes((uint)1u).CopyTo(buf, 4);
        BitConverter.GetBytes((uint)n).CopyTo(buf, 8);
        for (int i = 0; i < n; i++) buf[12 + i] = (byte)(jsonBytes[i] ^ key[i % 16]);
        ulong h = 14695981039346656037UL;
        unchecked {
            for (int i = 0; i < 12 + n; i++) {
                h ^= (ulong)buf[i];
                h *= 1099511628211UL;
            }
        }
        BitConverter.GetBytes(h).CopyTo(buf, 12 + n);
        File.WriteAllBytes(path, buf);
    }
}
'@
    }
    [GsModelIndexWriter]::Write((Join-Path $modelOutput 'index.dat'), $indexJsonBytes)
    Get-ChildItem -LiteralPath $pending -Recurse -File -Filter '*.pdb' | Remove-Item -Force
    Get-ChildItem -LiteralPath (Join-Path $modelOutput 'runtime') -File -Filter 'LICENSE*' -ErrorAction SilentlyContinue | Remove-Item -Force

    $stagedExe = Join-Path $pending 'gs_pre.exe'
    $stagedVer = (Get-Item -LiteralPath $stagedExe).VersionInfo.ProductVersion
    if (-not $stagedVer -or $stagedVer.Trim() -ne $preVersion) {
        throw "Delivery audit failed: gs_pre.exe ProductVersion ('$stagedVer') differs from CMakeLists.txt ($preVersion)."
    }
    $rootRegex = ([regex]::Escape($PSScriptRoot) -replace '\\\\', '[\\/]+')
    $forbiddenBinaryRegexes = @(
        $rootRegex,
        '\bGeosunPre\b',
        'ceres-src',
        '\bSpirula\b',
        '\bLoMa\b',
        'masks-small',
        'geometry-base',
        'C\+\+/CUDA/TensorRT'
    )
    $rawBytes = [IO.File]::ReadAllBytes($stagedExe)
    $asciiText = [Text.Encoding]::ASCII.GetString($rawBytes)
    $utf16Text = [Text.Encoding]::Unicode.GetString($rawBytes)
    foreach ($pattern in $forbiddenBinaryRegexes) {
        if ([regex]::IsMatch($asciiText, $pattern, [Text.RegularExpressions.RegexOptions]::IgnoreCase) -or
            [regex]::IsMatch($utf16Text, $pattern, [Text.RegularExpressions.RegexOptions]::IgnoreCase)) {
            throw "Delivery binary audit failed: forbidden pattern '$pattern' found in gs_pre.exe"
        }
    }
} else {
    Copy-Item -LiteralPath (Join-Path $PSScriptRoot 'docs\deployment.md') -Destination (Join-Path $pending 'README.md')
    # Only user-facing contracts; model preparation is a development task.
    New-Item -ItemType Directory -Path (Join-Path $pending 'docs') | Out-Null
    foreach ($name in @('input.md', 'output.md', 'cache.md')) {
        Copy-Item -LiteralPath (Join-Path $PSScriptRoot "docs\$name") -Destination (Join-Path $pending 'docs')
    }
    Copy-Item -LiteralPath (Join-Path $PSScriptRoot 'dependencies\licenses') -Destination $pending -Recurse
    Copy-Item -LiteralPath $manifestPath -Destination $modelOutput
    Copy-Item -LiteralPath (Join-Path $Models 'engines') -Destination $modelOutput -Recurse
}

function Get-PackageFiles([string]$Root) {
    $files = [ordered]@{}
    Get-ChildItem -LiteralPath $Root -Recurse -File | Where-Object Name -ne 'package.json' |
        Sort-Object FullName | ForEach-Object {
            $files[$_.FullName.Substring($Root.Length + 1).Replace('\', '/')] =
                (Get-FileHash -LiteralPath $_.FullName -Algorithm SHA256).Hash.ToLowerInvariant()
        }
    $files
}
$files = Get-PackageFiles $pending
if (-not $Delivery) {
    $record = [ordered]@{
        version = $info.version; revision = $info.revision; built_utc = $info.built_utc
        models = [ordered]@{ hardware_compatibility = $hardware; build_gpu = $manifest.gpu; tensorrt = $manifest.tensorrt }
        files = $files
    }
    [IO.File]::WriteAllText((Join-Path $pending 'package.json'), ($record | ConvertTo-Json -Depth 4), [Text.UTF8Encoding]::new($false))
}

& (Join-Path $pending (Split-Path -Leaf $program)) check-models --models $modelOutput --image $Image
if ($LASTEXITCODE) { throw "Packaged inference failed. Files remain in $pending" }
# Read back: the check must not have changed any delivered file.
$after = Get-PackageFiles $pending
if (($after.Keys -join "`n") -ne ($files.Keys -join "`n") -or
    @($files.Keys | Where-Object { $files[$_] -ne $after[$_] }).Count) {
    throw "Package files changed during verification. Files remain in $pending"
}
for ($attempt = 0; ; $attempt++) {
    try {
        [IO.Directory]::Move($pending, $destination)
        break
    } catch [IO.IOException], [UnauthorizedAccessException] {
        if ($attempt -ge 49) { throw }
        Start-Sleep -Milliseconds 100
    }
}

Write-Host "Package: $destination"
