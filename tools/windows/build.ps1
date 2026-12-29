[CmdletBinding()]
param(
    [ValidateRange(1, 2147483647)][int]$Jobs = 8,
    [switch]$Configure,
    [switch]$Tests,
    [switch]$Delivery
)
$ErrorActionPreference = 'Stop'
$projectRoot = Split-Path -Parent (Split-Path -Parent $PSScriptRoot)
Push-Location $projectRoot
try {
    $vswhere = Join-Path ${env:ProgramFiles(x86)} 'Microsoft Visual Studio\Installer\vswhere.exe'
    if (-not (Test-Path -LiteralPath $vswhere)) { throw 'Install the Visual Studio 2022 C++ desktop tools.' }
    $vs = & $vswhere -latest -products '*' -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath
    if ($LASTEXITCODE -or -not $vs) { throw 'Cannot find the Visual Studio C++ tools.' }
    Import-Module (Join-Path $vs 'Common7\Tools\Microsoft.VisualStudio.DevShell.dll')
    Enter-VsDevShell -VsInstallPath $vs -SkipAutomaticLocation -DevCmdArguments '-arch=x64 -host_arch=x64'
    # CMake writes cl's /showIncludes prefix into rules.ninja in the ANSI code page, so cl must
    # print in that code page too; under any other console code page Ninja records no header
    # dependencies and header edits rebuild nothing.
    $acp = [int](Get-ItemProperty -LiteralPath 'HKLM:\SYSTEM\CurrentControlSet\Control\Nls\CodePage').ACP
    & "$env:SystemRoot\System32\chcp.com" $acp | Out-Null
    if ($LASTEXITCODE) { throw "Cannot select console code page $acp for the build." }
    [Console]::OutputEncoding = [Text.Encoding]::GetEncoding($acp)
    if (-not (Get-Command ninja -ErrorAction SilentlyContinue)) {
        $ninjaRoot = Join-Path $vs 'Common7\IDE\CommonExtensions\Microsoft\CMake\Ninja'
        if (-not (Test-Path -LiteralPath (Join-Path $ninjaRoot 'ninja.exe'))) {
            throw 'Install Ninja or the Visual Studio C++ CMake tools.'
        }
        $env:PATH = $ninjaRoot + ';' + $env:PATH
    }
    $configurePreset = if ($Delivery) { 'windows-delivery' } else { 'windows' }
    $buildPreset = if ($Delivery) { 'release-delivery' } else { 'release' }
    $buildSubdir = if ($Delivery) { 'build\ninja-delivery' } else { 'build\ninja' }
    $exeName = if ($Delivery) { 'gs_pre.exe' } else { 'geosunpre.exe' }

    $buildRoot = Join-Path $projectRoot $buildSubdir
    $bin = Join-Path $buildRoot 'bin'
    $cache = Join-Path $buildRoot 'CMakeCache.txt'
    $needsConfigure = $Configure -or -not (Test-Path -LiteralPath $cache) -or
        -not (Test-Path -LiteralPath (Join-Path $buildRoot 'build.ninja'))
    if (-not $needsConfigure) {
        $needsConfigure = (Get-Item -LiteralPath (Join-Path $projectRoot 'CMakePresets.json')).LastWriteTimeUtc -gt
            (Get-Item -LiteralPath $cache).LastWriteTimeUtc
    }
    if ($needsConfigure) {
        & cmake --preset $configurePreset
        if ($LASTEXITCODE) { throw 'CMake configuration failed.' }
    }
    $targets = @('geosunpre', 'geosun_sdk', 'geosun_sdk_example')
    if ($Tests) { $targets += @('geosunpre_tests', 'geosun_sdk_tests') }
    & cmake --build --preset $buildPreset --target @targets --parallel $Jobs
    if ($LASTEXITCODE) { throw 'Native compilation failed.' }
    if (-not $env:CUDA_PATH) { throw 'CUDA_PATH must point to the CUDA Toolkit.' }
    function Copy-IfChanged([string]$Source, [string]$DestDir) {
        $dst = Join-Path $DestDir (Split-Path $Source -Leaf)
        $srcItem = Get-Item -LiteralPath $Source
        if (Test-Path -LiteralPath $dst) {
            $dstItem = Get-Item -LiteralPath $dst
            if ($srcItem.Length -eq $dstItem.Length -and $srcItem.LastWriteTimeUtc -eq $dstItem.LastWriteTimeUtc) {
                return
            }
        }
        Copy-Item -LiteralPath $Source -Destination $dst -Force
    }
    foreach ($dll in @('cudart64_12.dll', 'cublas64_12.dll', 'cublasLt64_12.dll',
                       'cusolver64_11.dll', 'cusparse64_12.dll', 'nvJitLink_120_0.dll',
                       'nvjpeg64_12.dll')) {
        Copy-IfChanged (Join-Path $env:CUDA_PATH "bin\$dll") $bin
    }
    $crt = Get-ChildItem -LiteralPath (Join-Path $vs 'VC\Redist\MSVC') -Directory | Where-Object Name -Match '^\d' | Sort-Object Name -Descending | Select-Object -First 1
    if (-not $crt) { throw 'Cannot find Visual Studio MSVC CRT redistributable directory.' }
    $crtDir = Join-Path $crt.FullName 'x64\Microsoft.VC143.CRT'
    if (-not (Test-Path -LiteralPath $crtDir)) { throw "Cannot find MSVC CRT directory: $crtDir" }
    Get-ChildItem -LiteralPath $crtDir -Filter '*.dll' | ForEach-Object { Copy-IfChanged $_.FullName $bin }
    Write-Host "Built: $bin\$exeName"
    Write-Host "Built: $buildRoot\sdk\bin\geosun_sdk.dll"
    Write-Host "Built: $buildRoot\sdk\bin\geosun_sdk_example.exe"
    if ($Tests) {
        Write-Host "Built: $bin\geosunpre_tests.exe"
        Write-Host "Built: $buildRoot\sdk\bin\geosun_sdk_tests.exe"
        & ctest --test-dir $buildRoot --output-on-failure
        if ($LASTEXITCODE) { throw 'Unit tests failed.' }
    }
} finally { Pop-Location }
