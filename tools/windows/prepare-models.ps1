[CmdletBinding()]
param(
    [string]$Models,
    [ValidateSet('fp32', 'tf32', 'fp16')][string]$MatcherPrecision = 'fp16',
    [ValidateSet('none', 'ampere_plus')][string]$HardwareCompatibility = 'none',
    [string]$OnnxFrom,
    [string]$OnnxBundle,
    [string[]]$Images,
    [ValidateSet('fp16', 'fp32')][string]$GeometryPrecision = 'fp16'
)
$ErrorActionPreference = 'Stop'
$projectRoot = Split-Path -Parent (Split-Path -Parent $PSScriptRoot)
if (-not $Models) { $Models = Join-Path $projectRoot 'models' }
if ($Images -and $Images.Count -ne 2) { throw '-Images requires two real image paths.' }
if ($OnnxBundle -and ($OnnxFrom -or $PSBoundParameters.ContainsKey('Models') -or $PSBoundParameters.ContainsKey('MatcherPrecision') -or $PSBoundParameters.ContainsKey('GeometryPrecision') -or $PSBoundParameters.ContainsKey('HardwareCompatibility'))) {
    throw '-OnnxBundle exports GPU-independent ONNX only; it cannot be combined with -Models, -OnnxFrom, -MatcherPrecision, -GeometryPrecision or -HardwareCompatibility.'
}

function Invoke-Tool([string]$Program, [string[]]$Arguments) {
    & $Program @Arguments
    if ($LASTEXITCODE) { throw "Model preparation failed: $Program (exit $LASTEXITCODE)" }
}

Push-Location $projectRoot
$environmentNames = @('UV_CACHE_DIR', 'UV_PYTHON_INSTALL_DIR', 'UV_PYTHON_BIN_DIR', 'PYTHONUTF8')
$previousEnvironment = @{}
foreach ($name in $environmentNames) { $previousEnvironment[$name] = [Environment]::GetEnvironmentVariable($name, 'Process') }
try {
    $cache = Join-Path $projectRoot '.cache\model-prepare'
    New-Item -ItemType Directory -Force -Path $cache | Out-Null
    $env:UV_CACHE_DIR = Join-Path $cache 'uv-cache'
    $env:UV_PYTHON_INSTALL_DIR = Join-Path $cache 'python'
    $env:UV_PYTHON_BIN_DIR = Join-Path $cache 'bin'
    $env:PYTHONUTF8 = '1'

    $uv = Get-Command uv -CommandType Application -ErrorAction SilentlyContinue
    if ($uv) { $uvPath = $uv.Source }
    else {
        $uvPath = Join-Path $cache 'uv\uv.exe'
        if (-not (Test-Path -LiteralPath $uvPath)) {
            $archive = Join-Path $cache 'uv.zip'
            $expectedUvSha256 = 'ddbfcee1ac615a0499f6aa97b5ec8ebdf3ee4a7714a48055ec2ba0030e3cf810'
            Write-Host 'Downloading the project-local model preparation tool...'
            Invoke-WebRequest -UseBasicParsing 'https://github.com/astral-sh/uv/releases/download/0.12.9/uv-x86_64-pc-windows-msvc.zip' -OutFile ($archive + '.pending')
            $actualUvSha256 = (Get-FileHash -LiteralPath ($archive + '.pending') -Algorithm SHA256).Hash.ToLowerInvariant()
            if ($actualUvSha256 -ne $expectedUvSha256) {
                Remove-Item -LiteralPath ($archive + '.pending') -Force -ErrorAction SilentlyContinue
                throw "Downloaded uv archive SHA256 mismatch: expected $expectedUvSha256, got $actualUvSha256"
            }
            Move-Item -LiteralPath ($archive + '.pending') -Destination $archive -Force
            Expand-Archive -LiteralPath $archive -DestinationPath (Join-Path $cache 'uv') -Force
        }
    }
    $pythonVersion = '3.11.13'
    $torchSpec = 'torch==2.8.0'
    $torchvisionSpec = 'torchvision==0.23.0'
    $torchIndex = 'https://download.pytorch.org/whl/cu128'
    $venvDir = Join-Path $cache 'venv'
    $python = Join-Path $venvDir 'Scripts\python.exe'
    $pyVerStamp = Join-Path $venvDir 'python_version.txt'
    $needVenv = (-not (Test-Path -LiteralPath $python)) -or
        (-not (Test-Path -LiteralPath $pyVerStamp)) -or
        ((Get-Content -Raw -LiteralPath $pyVerStamp).Trim() -ne $pythonVersion)
    if ($needVenv) {
        if (Test-Path -LiteralPath $venvDir) {
            Remove-Item -LiteralPath $venvDir -Recurse -Force
        }
        Invoke-Tool $uvPath @('python', 'install', $pythonVersion, '--no-bin')
        Invoke-Tool $uvPath @('venv', $venvDir, '--python', $pythonVersion, '--managed-python')
        Set-Content -LiteralPath $pyVerStamp -Value $pythonVersion -Encoding ASCII
    }
    $requirements = Join-Path $projectRoot 'tools\models\requirements.txt'
    $stamp = Join-Path $cache 'environment.sha256'
    $reqHash = (Get-FileHash -LiteralPath $requirements -Algorithm SHA256).Hash.ToLowerInvariant()
    $identitySeed = "$pythonVersion|$torchSpec|$torchvisionSpec|$torchIndex|$reqHash"
    $sha = [Security.Cryptography.SHA256]::Create()
    try {
        $identity = [BitConverter]::ToString($sha.ComputeHash([Text.Encoding]::UTF8.GetBytes($identitySeed))).Replace('-', '').ToLowerInvariant()
    } finally {
        $sha.Dispose()
    }
    if (-not (Test-Path -LiteralPath $stamp) -or (Get-Content -Raw -LiteralPath $stamp).Trim() -ne $identity) {
        Write-Host 'Installing the isolated model export/build environment (first run only)...'
        Invoke-Tool $uvPath @('pip', 'install', '--python', $python, $torchSpec, $torchvisionSpec, '--index-url', $torchIndex)
        Invoke-Tool $uvPath @('pip', 'install', '--python', $python, '-r', $requirements, '--extra-index-url', 'https://pypi.nvidia.com')
        Set-Content -LiteralPath $stamp -Value $identity -Encoding ASCII
    }
    $target = if ($OnnxBundle) { $OnnxBundle } else { $Models }
    $modelRoot = $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($target).TrimEnd([char[]]'\/')
    $arguments = @('-B', '-X', 'utf8', (Join-Path $projectRoot 'tools\models\prepare.py'))
    if ($OnnxBundle) { $arguments += @('--bundle', $modelRoot) }
    else { $arguments += @('--models', $modelRoot, '--matcher-precision', $MatcherPrecision, '--geometry-precision', $GeometryPrecision, '--hardware-compatibility', $HardwareCompatibility) }
    if ($OnnxFrom) { $arguments += @('--onnx-from', $OnnxFrom) }
    if ($Images) {
        $arguments += @('--images') + $Images
    }
    Invoke-Tool $python $arguments
    if (-not (Test-Path -LiteralPath $modelRoot)) {
        $pending = $modelRoot + '.pending'
        for ($attempt = 0; ; $attempt++) {
            try {
                [IO.Directory]::Move($pending, $modelRoot)
                break
            } catch [IO.IOException], [UnauthorizedAccessException] {
                if ($attempt -ge 49) {
                    throw "Cannot publish: $($_.Exception.Message) Verified files remain in '$pending'. Close programs using this directory and retry the same command."
                }
                Start-Sleep -Milliseconds 100
            }
        }
        Write-Host $(if ($OnnxBundle) { "ONNX bundle ready: $modelRoot" } else { "Models ready: $modelRoot" })
    }
} finally {
    foreach ($name in $environmentNames) { [Environment]::SetEnvironmentVariable($name, $previousEnvironment[$name], 'Process') }
    Pop-Location
}
