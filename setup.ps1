# SOMA-1 Windows setup
# Run from the repository root: .\setup.ps1

$ErrorActionPreference = "Stop"
$ModelSource = "gpt-oss:20b"
$SomaModel = "soma-1:latest"
$VenvPython = Join-Path $PSScriptRoot ".venv\Scripts\python.exe"

Write-Host ""
Write-Host "======================================" -ForegroundColor Cyan
Write-Host "          SOMA-1 SETUP" -ForegroundColor Cyan
Write-Host "======================================" -ForegroundColor Cyan
Write-Host ""

# 1. Check Ollama
$Ollama = Get-Command ollama -ErrorAction SilentlyContinue
if (-not $Ollama) {
    Write-Host "Ollama is not installed." -ForegroundColor Yellow
    Write-Host "Install Ollama for Windows from https://ollama.com/download"
    Write-Host "Then close and reopen PowerShell and run .\setup.ps1 again."
    exit 1
}

Write-Host "[1/5] Ollama found." -ForegroundColor Green
ollama --version

# 2. Download the base model if not already present
Write-Host ""
Write-Host "[2/5] Checking model $ModelSource ..."
$ModelList = ollama list
if ($LASTEXITCODE -ne 0) {
    throw "Ollama is installed but its local service is not responding. Start Ollama and retry."
}

if ($ModelList -notmatch [regex]::Escape($ModelSource)) {
    Write-Host "Downloading $ModelSource. This is a large download (about 13 GB)." -ForegroundColor Yellow
    ollama pull $ModelSource
    if ($LASTEXITCODE -ne 0) { throw "Model download failed." }
} else {
    Write-Host "$ModelSource is already available." -ForegroundColor Green
}

# 3. Create the SOMA alias from the base model
Write-Host ""
Write-Host "[3/5] Creating SOMA model alias ..."
$Modelfile = Join-Path $env:TEMP "SOMA-1-Modelfile"
Set-Content -Path $Modelfile -Value "FROM $ModelSource" -Encoding ascii
ollama create $SomaModel -f $Modelfile
if ($LASTEXITCODE -ne 0) { throw "Could not create $SomaModel." }
Remove-Item $Modelfile -Force -ErrorAction SilentlyContinue

# 4. Prepare Python environment
Write-Host ""
Write-Host "[4/5] Preparing Python environment ..."
if (-not (Test-Path $VenvPython)) {
    python -m venv (Join-Path $PSScriptRoot ".venv")
    if ($LASTEXITCODE -ne 0) { throw "Could not create Python virtual environment. Install Python 3.10+ and retry." }
}
& $VenvPython -m pip install --upgrade pip
if ($LASTEXITCODE -ne 0) { throw "Could not upgrade pip." }
& $VenvPython -m pip install -r (Join-Path $PSScriptRoot "requirements.txt")
if ($LASTEXITCODE -ne 0) { throw "Python dependency installation failed." }

# 5. Check files needed by the current agent
Write-Host ""
Write-Host "[5/5] Checking SOMA support files ..."
$RequiredFiles = @(
    "github_inspector_v2.py",
    "clinvar_tool.py",
    "local_clinvar_tool.py",
    "variant_validator.py"
)
$Missing = @()
foreach ($File in $RequiredFiles) {
    if (Test-Path (Join-Path $PSScriptRoot $File)) {
        Write-Host "Found: $File" -ForegroundColor Green
    } else {
        Write-Host "Missing: $File" -ForegroundColor Yellow
        $Missing += $File
    }
}

Write-Host ""
if ($Missing.Count -gt 0) {
    Write-Host "Model and Python environment are prepared, but SOMA cannot fully start yet." -ForegroundColor Yellow
    Write-Host "Missing support modules: $($Missing -join ', ')"
    Write-Host "These must be added to the repository before teammates can run the full agent."
} else {
    Write-Host "Setup complete. Start SOMA with:" -ForegroundColor Green
    Write-Host ".\.venv\Scripts\python.exe .\soma_agent.py" -ForegroundColor Cyan
}
