[CmdletBinding()]
param(
    [Parameter(Mandatory)] [string]$Preprocess,
    [Parameter(Mandatory)] [string]$Trainer,
    [Parameter(Mandatory)]
    [ValidatePattern('\A[0-9]+\.[0-9]+\.[0-9]+(?:-rc\.[1-9][0-9]*)?\z')]
    [string]$SdkVersion,
    [string]$Output,
    [string]$Image,
    [switch]$Delivery,
    [switch]$AllowDirty
)
# Assemble a Windows x64 C++ SDK package from a paired preprocess package,
# a paired headless trainer package, and the current SDK build.
$ErrorActionPreference = 'Stop'
$projectRoot = Split-Path -Parent (Split-Path -Parent $PSScriptRoot)
$SdkVersion = $SdkVersion.ToLowerInvariant()
if (-not $Output) {
    $Output = Join-Path $projectRoot "packages\Geosun-3DGS-SDK-$SdkVersion-Windows-x64"
}
$destination = $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($Output).TrimEnd([char[]]'\/')
$pending = "$destination.pending"
$archive = "$destination.zip"
foreach ($path in @($destination, $pending, $archive, "$archive.pending", "$archive.sha256")) {
    if (Test-Path -LiteralPath $path) { throw "Choose a new -Output. Already exists: $path" }
}

function Resolve-Dir([string]$Path) {
    $full = $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($Path).TrimEnd([char[]]'\/')
    if (-not (Test-Path -LiteralPath $full -PathType Container)) { throw "Not a package directory: $full" }
    $full
}
function Get-Sha256([string]$Path) { (Get-FileHash -LiteralPath $Path -Algorithm SHA256).Hash.ToLowerInvariant() }
function Get-Files([string]$Root) {
    $files = [ordered]@{}
    Get-ChildItem -LiteralPath $Root -Recurse -File | Sort-Object FullName | ForEach-Object {
        $files[$_.FullName.Substring($Root.Length + 1).Replace('\', '/')] = Get-Sha256 $_.FullName
    }
    $files
}
function Test-Package([string]$Root, $Record, [string]$Name) {
    $expected = @($Record.files.PSObject.Properties.Name | Sort-Object)
    $actual = Get-Files $Root
    $present = @($actual.Keys | Where-Object { $_ -ne 'package.json' } | Sort-Object)
    if (($expected -join "`n") -ne ($present -join "`n")) { throw "$Name file list differs from its package.json: $Root" }
    $bad = @($expected | Where-Object { $actual[$_] -ne $Record.files.$_ })
    if ($bad.Count) { throw "$Name files differ from package.json: $($bad -join ', ')" }
}
function Read-Record([string]$Root) {
    $path = Join-Path $Root 'package.json'
    if (-not (Test-Path -LiteralPath $path -PathType Leaf)) { throw "No package.json in $Root" }
    Get-Content -Raw -Encoding UTF8 -LiteralPath $path | ConvertFrom-Json
}

$Preprocess = Resolve-Dir $Preprocess
$Trainer = Resolve-Dir $Trainer

if ($Delivery) {
    if (-not $AllowDirty) {
        $dirtyStatus = & git -C $projectRoot status --porcelain -- src sdk cmake dependencies configs docs tools CMakeLists.txt CMakePresets.json package.ps1 run.ps1
        if ($LASTEXITCODE) { throw 'Cannot verify the source revision for delivery SDK packaging.' }
        if ($dirtyStatus) { throw 'Working tree has uncommitted or untracked source changes. Commit/clean before packaging delivery SDK, or pass -AllowDirty.' }
    }
    if (-not (Test-Path -LiteralPath (Join-Path $Preprocess 'gs_pre.exe') -PathType Leaf)) {
        throw "Not a delivery preprocess package (missing gs_pre.exe): $Preprocess"
    }
    if (-not (Test-Path -LiteralPath (Join-Path $Preprocess 'models/index.dat') -PathType Leaf)) {
        throw "Not a delivery preprocess package (missing models/index.dat): $Preprocess"
    }
    if (-not (Test-Path -LiteralPath (Join-Path $Trainer 'bin/gs_train.exe') -PathType Leaf)) {
        throw "Not a delivery trainer package (missing bin/gs_train.exe): $Trainer"
    }
} else {
    $pre = Read-Record $Preprocess
    $train = Read-Record $Trainer
    if ($pre.models.hardware_compatibility -ne 'ampere_plus') {
        throw 'SDK delivery requires an ampere_plus preprocess package. Create it with package.ps1.'
    }
    if (-not (Test-Path -LiteralPath (Join-Path $Preprocess 'geosunpre.exe') -PathType Leaf)) {
        throw "Not a GeosunPre package: $Preprocess"
    }
    if (-not (Test-Path -LiteralPath (Join-Path $Trainer 'bin/GeosunSplat.exe') -PathType Leaf)) {
        throw "Not a trainer package: $Trainer"
    }

    if (-not $AllowDirty) {
        if ($pre.revision -notmatch '^[0-9a-f]{7,40}$') { throw "GeosunPre package is not from a commit: $($pre.revision)" }
        if ($train.revision -notmatch '^[0-9a-f]{7,40}$') { throw "Trainer package is not from a commit: $($train.revision)" }
        if ($null -ne $train.dirty) { throw 'Trainer package was made by a packager that allowed uncommitted sources. Repackage it.' }
        $pairRev = [string]$train.geosunpre_revision
        $n = [Math]::Min($pairRev.Length, $pre.revision.Length)
        if ($n -lt 7 -or $pairRev.Substring(0, $n) -ne $pre.revision.Substring(0, $n)) {
            throw "Trainer is paired with GeosunPre $pairRev, not $($pre.revision)."
        }
    }
    Test-Package $Preprocess $pre 'GeosunPre'
    Test-Package $Trainer $train 'Trainer'
}

if (-not $Image) {
    $bundleImages = @(Get-ChildItem -LiteralPath (Join-Path $projectRoot 'packages') -Directory -Filter 'onnx-bundle*' -ErrorAction SilentlyContinue |
        Sort-Object LastWriteTimeUtc -Descending |
        ForEach-Object { Join-Path $_.FullName 'images\A.jpg' })
    $Image = @($bundleImages +
        (Join-Path $projectRoot '.cache\model-prepare\source\LoMa-8fb59c458f2a2ef44314f462467b229c27786bf0\assets\0015_A.jpg')) |
        Where-Object { Test-Path -LiteralPath $_ -PathType Leaf } | Select-Object -First 1
}
if (-not $Image -or -not (Test-Path -LiteralPath $Image -PathType Leaf)) {
    throw 'Specify -Image with a real photograph for model verification.'
}

$expectedBaseVer = ($SdkVersion -replace '-rc\.\d+$', '')
$preCmakePath = Join-Path $projectRoot 'CMakeLists.txt'
$preCmakeRaw = Get-Content -Raw -Encoding UTF8 -LiteralPath $preCmakePath
if ($preCmakeRaw -notmatch 'project\s*\(\s*GeosunPre\s+VERSION\s+([0-9]+\.[0-9]+\.[0-9]+)') {
    throw "Cannot parse project(GeosunPre VERSION ...) from $preCmakePath"
}
if ($Matches[1] -ne $expectedBaseVer) {
    throw "GeosunPre CMakeLists.txt VERSION ($($Matches[1])) differs from -SdkVersion base ($expectedBaseVer)."
}
$splatCmakePath = Join-Path (Split-Path -Parent $projectRoot) 'GeosunSplat\CMakeLists.txt'
if (Test-Path -LiteralPath $splatCmakePath -PathType Leaf) {
    $splatCmakeRaw = Get-Content -Raw -Encoding UTF8 -LiteralPath $splatCmakePath
    if ($splatCmakeRaw -notmatch 'project\s*\(\s*GeosunSplat\s+VERSION\s+([0-9]+\.[0-9]+\.[0-9]+)') {
        throw "Cannot parse project(GeosunSplat VERSION ...) from $splatCmakePath"
    }
    if ($Matches[1] -ne $expectedBaseVer) {
        throw "GeosunSplat CMakeLists.txt VERSION ($($Matches[1])) differs from -SdkVersion base ($expectedBaseVer)."
    }
}

$buildRel = if ($Delivery) { 'build\ninja-delivery' } else { 'build\ninja' }
$sdkDll = Join-Path $projectRoot "$buildRel\sdk\bin\geosun_sdk.dll"
$sdkLib = Join-Path $projectRoot "$buildRel\sdk\lib\geosun_sdk.lib"
if (-not (Test-Path -LiteralPath $sdkDll -PathType Leaf) -or -not (Test-Path -LiteralPath $sdkLib -PathType Leaf)) {
    throw "Build geosun_sdk in $buildRel with tools\windows\build.ps1 before assembling the SDK package."
}

New-Item -ItemType Directory -Path (Join-Path $pending 'include') | Out-Null
New-Item -ItemType Directory -Path (Join-Path $pending 'lib') | Out-Null
New-Item -ItemType Directory -Path (Join-Path $pending 'bin') | Out-Null
New-Item -ItemType Directory -Path (Join-Path $pending 'runtime') | Out-Null
New-Item -ItemType Directory -Path (Join-Path $pending 'examples') | Out-Null

Copy-Item -LiteralPath (Join-Path $projectRoot 'sdk\include\geosun_sdk.h') -Destination (Join-Path $pending 'include')
Copy-Item -LiteralPath (Join-Path $projectRoot 'sdk\include\geosun_sdk.hpp') -Destination (Join-Path $pending 'include')
Copy-Item -LiteralPath $sdkLib -Destination (Join-Path $pending 'lib')
Copy-Item -LiteralPath $sdkDll -Destination (Join-Path $pending 'bin')
Copy-Item -LiteralPath $Preprocess -Destination (Join-Path $pending 'runtime\preprocess') -Recurse
Copy-Item -LiteralPath $Trainer -Destination (Join-Path $pending 'runtime\trainer') -Recurse
New-Item -ItemType Directory -Path (Join-Path $pending 'examples\cpp_host') | Out-Null
foreach ($exFile in @('CMakeLists.txt', 'main.cpp')) {
    Copy-Item -LiteralPath (Join-Path $projectRoot "sdk\examples\cpp_host\$exFile") -Destination (Join-Path $pending "examples\cpp_host\$exFile")
}
if (-not $Delivery) {
    Copy-Item -LiteralPath (Join-Path $projectRoot 'sdk\README.md') -Destination (Join-Path $pending 'README.md')
}

$utf8 = [Text.UTF8Encoding]::new($false)
$sdkFiles = [ordered]@{
    'include/geosun_sdk.h' = Get-Sha256 (Join-Path $pending 'include/geosun_sdk.h')
    'include/geosun_sdk.hpp' = Get-Sha256 (Join-Path $pending 'include/geosun_sdk.hpp')
    'lib/geosun_sdk.lib' = Get-Sha256 (Join-Path $pending 'lib/geosun_sdk.lib')
    'bin/geosun_sdk.dll' = Get-Sha256 (Join-Path $pending 'bin/geosun_sdk.dll')
    'examples/cpp_host/CMakeLists.txt' = Get-Sha256 (Join-Path $pending 'examples/cpp_host/CMakeLists.txt')
    'examples/cpp_host/main.cpp' = Get-Sha256 (Join-Path $pending 'examples/cpp_host/main.cpp')
}
if ($Delivery) {
    $runtimeFiles = Get-Files (Join-Path $pending 'runtime')
    foreach ($rel in $runtimeFiles.Keys) {
        $sdkFiles["runtime/$rel"] = $runtimeFiles[$rel]
    }
    $record = [ordered]@{
        name = 'Geosun 3DGS SDK'
        version = $SdkVersion
        abi_version = 1
        platform = 'Windows-x64'
        files = $sdkFiles
    }
} else {
    $sdkFiles['README.md'] = Get-Sha256 (Join-Path $pending 'README.md')
    $record = [ordered]@{
        name = 'Geosun 3DGS SDK'
        version = $SdkVersion
        abi_version = 1
        platform = 'Windows-x64'
        preprocess = [ordered]@{
            version = $pre.version; revision = $pre.revision
            hardware_compatibility = $pre.models.hardware_compatibility
            build_gpu = $pre.models.build_gpu
            package_json_sha256 = Get-Sha256 (Join-Path $pending 'runtime/preprocess/package.json')
        }
        trainer = [ordered]@{
            name = $train.name; version = $train.version; revision = $train.revision
            cuda_architectures = $train.cuda_architectures
            package_json_sha256 = Get-Sha256 (Join-Path $pending 'runtime/trainer/package.json')
        }
        files = $sdkFiles
    }
}
[IO.File]::WriteAllText((Join-Path $pending 'sdk.json'), ($record | ConvertTo-Json -Depth 4), $utf8)

function Move-WithRetry([string]$Source, [string]$Target) {
    for ($attempt = 0; ; $attempt++) {
        try {
            if (Test-Path -LiteralPath $Source -PathType Container) {
                [IO.Directory]::Move($Source, $Target)
            } else {
                [IO.File]::Move($Source, $Target)
            }
            return
        } catch [IO.IOException], [UnauthorizedAccessException] {
            if ($attempt -ge 49) { throw }
            Start-Sleep -Milliseconds 100
        }
    }
}

if (-not $Delivery) {
    Test-Package (Join-Path $pending 'runtime\preprocess') $pre 'Packaged GeosunPre'
    Test-Package (Join-Path $pending 'runtime\trainer') $train 'Packaged trainer'
} else {
    $forbiddenFiles = Get-ChildItem -LiteralPath $pending -Recurse -File | Where-Object {
        $_.Name -in @('package.json', 'manifest.json', 'trainer.json', 'README.md', 'THIRD_PARTY_LICENSES.md', 'GeosunSplat.exe', 'geosunpre.exe') -or
        $_.Name -like 'LICENSE*' -or
        $_.Extension -in @('.pdb', '.engine')
    }
    if ($forbiddenFiles) {
        $badPaths = ($forbiddenFiles | ForEach-Object { $_.FullName.Substring($pending.Length + 1) }) -join ', '
        throw "Delivery audit failed: forbidden files in stage: $badPaths"
    }
    foreach ($forbiddenDir in @('runtime\preprocess\docs', 'runtime\preprocess\licenses', 'runtime\trainer\share', 'runtime\trainer\config')) {
        if (Test-Path -LiteralPath (Join-Path $pending $forbiddenDir)) {
            throw "Delivery audit failed: forbidden directory in stage: $forbiddenDir"
        }
    }
    $rootRegex = ([regex]::Escape($projectRoot) -replace '\\\\', '[\\/]+')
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
    foreach ($binRel in @('runtime\preprocess\gs_pre.exe', 'bin\geosun_sdk.dll')) {
        $binPath = Join-Path $pending $binRel
        $rawBytes = [IO.File]::ReadAllBytes($binPath)
        $ascii = [Text.Encoding]::ASCII.GetString($rawBytes)
        $utf16 = [Text.Encoding]::Unicode.GetString($rawBytes)
        foreach ($pattern in $forbiddenBinaryRegexes) {
            if ([regex]::IsMatch($ascii, $pattern, [Text.RegularExpressions.RegexOptions]::IgnoreCase) -or
                [regex]::IsMatch($utf16, $pattern, [Text.RegularExpressions.RegexOptions]::IgnoreCase)) {
                throw "Delivery binary audit failed: forbidden pattern '$pattern' found in $binRel"
            }
        }
    }
}
$before = Get-Files $pending

$preExePath = if ($Delivery) { Join-Path $pending 'runtime\preprocess\gs_pre.exe' } else { Join-Path $pending 'runtime\preprocess\geosunpre.exe' }
$trainExePath = if ($Delivery) { Join-Path $pending 'runtime\trainer\bin\gs_train.exe' } else { Join-Path $pending 'runtime\trainer\bin\GeosunSplat.exe' }
$sdkDllPath = Join-Path $pending 'bin\geosun_sdk.dll'

$preProductVer = (Get-Item -LiteralPath $preExePath).VersionInfo.ProductVersion
if (-not $preProductVer -or $preProductVer.Trim() -ne $expectedBaseVer) {
    throw "Packaged preprocess ProductVersion ('$preProductVer') differs from -SdkVersion base ($expectedBaseVer). Rebuild preprocess."
}
$sdkProductVer = (Get-Item -LiteralPath $sdkDllPath).VersionInfo.ProductVersion
if (-not $sdkProductVer -or $sdkProductVer.Trim() -ne $expectedBaseVer) {
    throw "Packaged geosun_sdk.dll ProductVersion ('$sdkProductVer') differs from -SdkVersion base ($expectedBaseVer). Rebuild geosun_sdk."
}

$preModelsPath = Join-Path $pending 'runtime\preprocess\models'
& $preExePath check-models --models $preModelsPath --image $Image
if ($LASTEXITCODE) { throw "Packaged preprocess inference failed. Files remain in $pending" }
$version = & $trainExePath --version
if ($LASTEXITCODE) { throw "Packaged trainer failed to start. Files remain in $pending" }
Write-Host ($version -join "`n")
$trainProductVer = (Get-Item -LiteralPath $trainExePath).VersionInfo.ProductVersion
if (-not $trainProductVer -or $trainProductVer.Trim() -ne $expectedBaseVer) {
    throw "Packaged trainer ProductVersion ('$trainProductVer') differs from -SdkVersion base ($expectedBaseVer). Rebuild trainer."
}

# Standalone compile & smoke test of examples/cpp_host against the staged SDK layout.
$exampleBuild = Join-Path ([IO.Path]::GetTempPath()) "geosun-sdk-example-check-$PID"
if (Test-Path -LiteralPath $exampleBuild) { Remove-Item -LiteralPath $exampleBuild -Recurse -Force }
try {
    $vswhere = Join-Path ${env:ProgramFiles(x86)} 'Microsoft Visual Studio\Installer\vswhere.exe'
    $vs = & $vswhere -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath
    if ($LASTEXITCODE -or -not $vs) { throw 'Cannot locate Visual Studio C++ tools for example verification.' }
    Import-Module (Join-Path $vs 'Common7\Tools\Microsoft.VisualStudio.DevShell.dll')
    Enter-VsDevShell -VsInstallPath $vs -SkipAutomaticLocation -DevCmdArguments '-arch=x64 -host_arch=x64'
    $ninjaRoot = Join-Path $vs 'Common7\IDE\CommonExtensions\Microsoft\CMake\Ninja'
    if (Test-Path -LiteralPath (Join-Path $ninjaRoot 'ninja.exe')) {
        $env:PATH = $ninjaRoot + ';' + $env:PATH
    }
    & cmake -S (Join-Path $pending 'examples\cpp_host') -B $exampleBuild -G Ninja -DCMAKE_BUILD_TYPE=Release
    if ($LASTEXITCODE) { throw "Standalone example configure failed. Files remain in $pending" }
    & cmake --build $exampleBuild
    if ($LASTEXITCODE) { throw "Standalone example build failed. Files remain in $pending" }
    $smokeOut = & (Join-Path $exampleBuild 'geosun_sdk_example.exe') smoke --runtime-root (Join-Path $pending 'runtime')
    if ($LASTEXITCODE) { throw "Standalone example smoke failed. Files remain in $pending" }
    $smokeText = ($smokeOut -join "`n")
    Write-Host $smokeText
    if ($smokeText -notmatch "Geosun SDK v$([regex]::Escape($expectedBaseVer))\b") {
        throw "Packaged geosun_sdk.dll version differs from -SdkVersion base ($expectedBaseVer). Rebuild geosun_sdk."
    }
} finally {
    if (Test-Path -LiteralPath $exampleBuild) { Remove-Item -LiteralPath $exampleBuild -Recurse -Force }
}

$after = Get-Files $pending
if (($after.Keys -join "`n") -ne ($before.Keys -join "`n") -or
    @($before.Keys | Where-Object { $before[$_] -ne $after[$_] }).Count) {
    throw "SDK package files changed during verification. Files remain in $pending"
}
Move-WithRetry $pending $destination

& "$env:SystemRoot\System32\tar.exe" --format zip -c -f "$archive.pending" -C (Split-Path $destination) (Split-Path $destination -Leaf)
if ($LASTEXITCODE) { throw "Cannot create archive for $destination" }
Move-WithRetry "$archive.pending" $archive
[IO.File]::WriteAllText("$archive.sha256", "$(Get-Sha256 $archive)  $(Split-Path $archive -Leaf)`n", $utf8)
Write-Host "SDK Package: $destination"
Write-Host "Archive: $archive"
