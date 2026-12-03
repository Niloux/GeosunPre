[CmdletBinding()]
param(
    [string]$Models,
    [string]$Sam3,
    [switch]$ExportRefs
)
$ErrorActionPreference = 'Stop'
$projectRoot = Split-Path -Parent (Split-Path -Parent $PSScriptRoot)
if (-not $Models) { $Models = Join-Path $projectRoot 'models' }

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
            Write-Host 'Downloading the project-local model preparation tool...'
            Invoke-WebRequest -UseBasicParsing 'https://github.com/astral-sh/uv/releases/download/0.12.9/uv-x86_64-pc-windows-msvc.zip' -OutFile ($archive + '.pending')
            Move-Item -LiteralPath ($archive + '.pending') -Destination $archive -Force
            Expand-Archive -LiteralPath $archive -DestinationPath (Join-Path $cache 'uv') -Force
        }
    }
    $python = Join-Path $cache 'venv\Scripts\python.exe'
    if (-not (Test-Path -LiteralPath $python)) {
        Invoke-Tool $uvPath @('python', 'install', '3.11.13', '--no-bin')
        Invoke-Tool $uvPath @('venv', (Join-Path $cache 'venv'), '--python', '3.11.13', '--managed-python')
    }
    $requirements = Join-Path $projectRoot 'tools\models\requirements.txt'
    $stamp = Join-Path $cache 'environment.sha256'
    $identity = (Get-FileHash -LiteralPath $requirements -Algorithm SHA256).Hash
    if (-not (Test-Path -LiteralPath $stamp) -or (Get-Content -Raw -LiteralPath $stamp).Trim() -ne $identity) {
        Write-Host 'Installing the isolated model export environment (first run only)...'
        Invoke-Tool $uvPath @('pip', 'install', '--python', $python, 'torch==2.8.0', 'torchvision==0.23.0', '--index-url', 'https://download.pytorch.org/whl/cu128')
        Invoke-Tool $uvPath @('pip', 'install', '--python', $python, '-r', $requirements)
        Invoke-Tool $uvPath @('pip', 'uninstall', '--python', $python, 'ultralytics', 'clip')
        Set-Content -LiteralPath $stamp -Value $identity -Encoding ASCII
    }

    $modelRoot = $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($Models).TrimEnd([char[]]'\/')
    if (Test-Path -LiteralPath $modelRoot) { throw "Choose a new -Models directory. Already exists: $modelRoot" }
    $pending = $modelRoot + '.pending'
    $arguments = @('-B', '-X', 'utf8', (Join-Path $projectRoot 'tools\models\export_gsw.py'), '--out', $pending, '--write-manifest')
    if ($Sam3) { $arguments += @('--sam3', $Sam3) }
    if ($ExportRefs) { $arguments += '--export-refs' }
    Invoke-Tool $python $arguments

    for ($attempt = 0; ; $attempt++) {
        try {
            [IO.Directory]::Move($pending, $modelRoot)
            break
        } catch [IO.IOException], [UnauthorizedAccessException] {
            if ($attempt -ge 49) {
                throw "Cannot publish: $($_.Exception.Message) Verified files remain in '$pending'. Close programs using this directory and retry."
            }
            Start-Sleep -Milliseconds 100
        }
    }
    Write-Host "Models ready: $modelRoot"
} finally {
    foreach ($name in $environmentNames) { [Environment]::SetEnvironmentVariable($name, $previousEnvironment[$name], 'Process') }
    Pop-Location
}
