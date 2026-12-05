# Card Arena Bot - uninstall. Removes the bot from the dashboard bots folder.
# config.local.json is kept as config.local.backup.json next to Uninstall.bat.
# Vault entries (settings, logs) stay unless -VaultLoeschen is given.
param([switch]$VaultLoeschen)
$ErrorActionPreference = 'Stop'
$Home_ = if ($env:DASHBOARD_CONTROL_HOME) { $env:DASHBOARD_CONTROL_HOME } else { Join-Path $HOME '.bot-control-center' }
$markerDatei = Join-Path $Home_ 'install.json'
if (-not (Test-Path $markerDatei)) { Write-Host "  Kein Dashboard gefunden - nichts zu tun. / No dashboard found - nothing to do."; exit 0 }
$marker = Get-Content $markerDatei -Raw -Encoding UTF8 | ConvertFrom-Json
$cfg = Get-Content $marker.config -Raw -Encoding UTF8 | ConvertFrom-Json
$Ziel = Join-Path $cfg.bots_path 'card-arena'
$laeuft = Get-CimInstance Win32_Process -Filter "Name='python.exe'" -ErrorAction SilentlyContinue | Where-Object { $_.CommandLine -and $_.CommandLine -like "*$Ziel*" }
if ($laeuft) { Write-Host "  Bitte den Bot erst im Dashboard stoppen. / Please stop the bot in the dashboard first." -ForegroundColor Red; exit 1 }
$lokal = Join-Path $Ziel 'config.local.json'
if (Test-Path $lokal) {
  Copy-Item $lokal (Join-Path (Split-Path -Parent $PSScriptRoot) 'config.local.backup.json') -Force
  Write-Host "  config.local.json gesichert als config.local.backup.json / saved as config.local.backup.json"
}
if (Test-Path $Ziel) { Remove-Item $Ziel -Recurse -Force }
$vault = Join-Path (Join-Path $cfg.obsidian_vault $cfg.vault_root_folder) 'card-arena'
if ($VaultLoeschen -and (Test-Path $vault)) { Remove-Item $vault -Recurse -Force }
elseif (Test-Path $vault) {
  Remove-Item (Join-Path $vault 'manifest.yaml') -Force -ErrorAction SilentlyContinue
}
Write-Host "  Card Arena Bot entfernt. / Card Arena Bot removed." -ForegroundColor Green
