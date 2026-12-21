# simulate.py appends the workflow's Windows step and runs it in a temporary directory.
$ErrorActionPreference = 'Stop'
if ($IsWindows -or (Get-PSDrive C -ErrorAction SilentlyContinue)) { throw 'Expected a temporary C: drive on Unix' }
$null = New-PSDrive -PSProvider FileSystem -Name C -Root $PSScriptRoot
$env:GITHUB_ENV = Join-Path $PSScriptRoot 'env'
$env:GITHUB_PATH = Join-Path $PSScriptRoot 'path'
$bin = 'C:\Program Files\MiKTeX\miktex\bin\x64'
$data = 'C:\ProgramData\MiKTeX'
function New-MockTree($omit) {
    $null = New-Item -ItemType Directory -Force $bin
    foreach ($name in 'latex.exe','kpsewhich.exe','miktex.exe','initexmf.exe','latexmk.exe','dvips.exe','dvipng.exe') {
        if ($name -ne $omit) { $null = New-Item -ItemType File -Force (Join-Path $bin $name) }
    }
    if ($omit -ne 'data') { $null = New-Item -ItemType Directory -Force $data }
}
if ($env:CASE -in 'cached','broken') { New-MockTree $env:OMIT }

function choco {
    if ($args[1] -ne 'miktex') { return }
    if ((Test-Path 'C:\Program Files\MiKTeX') -or (Test-Path $data)) { throw 'Incomplete tree still present' }
    Write-Host 'Mock MiKTeX install'
    $global:tries++
    if ($env:CASE -eq 'other') { $global:LASTEXITCODE = 5; return }
    if ($env:CASE -eq 'timeout' -or ($env:CASE -eq 'recover' -and $global:tries -eq 1)) {
        $global:LASTEXITCODE = 1
        'miktexsetup_standalone: Timeout was reached'
        return
    }
    New-MockTree $env:BROKEN
    $global:LASTEXITCODE = 0
}
function kpsewhich($file) {
    if ($env:OMIT -eq $file -and !$global:repaired) { $global:LASTEXITCODE = 1; return }
    $global:LASTEXITCODE = 0
    Join-Path $bin 'latex.exe'
}
function miktex {
    $global:LASTEXITCODE = 0
    if ($args[2] -eq 'update-package-database') { Write-Host 'Mock refresh' }
    if ($args[2] -eq 'info') { return 'false' }
    if ($args[2] -eq 'install' -and $args[1] -eq 'packages') {
        Write-Host "Mock repair $($args[3])"
        $global:repaired = $true
    }
    if ($args[1] -eq 'links') { New-MockTree '' }
}
function Start-Sleep([int]$Seconds) { Write-Host "Mock sleep $Seconds" }
function initexmf { $global:LASTEXITCODE = 0 }
function latex { $global:LASTEXITCODE = 0 }
function latexmk { $global:LASTEXITCODE = 0 }
function dvips { $global:LASTEXITCODE = 0 }
function dvipng { $global:LASTEXITCODE = 0 }
