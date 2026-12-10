#Requires -Version 5.1
Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'

$Repo = 'jukefr/itsy'
$InstallDir = if ($env:ITSY_INSTALL_DIR) {
    $env:ITSY_INSTALL_DIR
} elseif ($env:LOCALAPPDATA) {
    Join-Path $env:LOCALAPPDATA 'itsy\bin'
} else {
    Join-Path $HOME '.local\bin'
}

# Ensure TLS 1.2 on Windows PowerShell 5.1 (GitHub API requires TLS 1.2+).
try {
    [Net.ServicePointManager]::SecurityProtocol = [Net.ServicePointManager]::SecurityProtocol -bor [Net.SecurityProtocolType]::Tls12
} catch {
    # PowerShell 7+ negotiates TLS automatically.
}

# Detect native CPU architecture even when invoked from 32-bit PowerShell on 64-bit Windows.
$rawArch = if ($env:PROCESSOR_ARCHITEW6432) {
    $env:PROCESSOR_ARCHITEW6432
} else {
    $env:PROCESSOR_ARCHITECTURE
}

switch -Regex ($rawArch) {
    '^(AMD64|X64|x86_64)$' {
        $targets = @('x86_64-pc-windows-msvc', 'x86_64-pc-windows-gnu')
    }
    '^(ARM64|AARCH64)$' {
        $targets = @('aarch64-pc-windows-msvc')
    }
    default {
        Write-Error ("No prebuilt Windows binary for {0} yet. Build from source instead:`n  cargo install --git https://github.com/{1}.git" -f $rawArch, $Repo)
        exit 1
    }
}

$headers = @{
    Accept       = 'application/vnd.github+json'
    'User-Agent' = 'itsy-installer'
}

Write-Host "Finding latest itsy release for Windows ($rawArch)..."
$releases = Invoke-RestMethod -Uri "https://api.github.com/repos/$Repo/releases" -Headers $headers
if ($releases -isnot [System.Array]) {
    $releases = @($releases)
}

$selectedRelease = $null
$selectedAsset = $null

:releaseLoop foreach ($rel in $releases) {
    if ($rel.draft) { continue }
    $assets = @($rel.assets)
    foreach ($target in $targets) {
        $suffix = "$target.zip"
        $match = $assets | Where-Object {
            $_.name -like "*$suffix" -and -not [string]::IsNullOrEmpty($_.browser_download_url)
        } | Select-Object -First 1
        if ($null -ne $match) {
            $selectedRelease = $rel
            $selectedAsset = $match
            break releaseLoop
        }
    }
}

if ($null -eq $selectedAsset) {
    Write-Error "Could not find a prebuilt Windows release archive for $rawArch on GitHub."
    exit 1
}

$tag = $selectedRelease.tag_name
$assetName = $selectedAsset.name
$assetUrl = $selectedAsset.browser_download_url
$sumsAsset = @($selectedRelease.assets) | Where-Object { $_.name -ieq 'SHA256SUMS.txt' } | Select-Object -First 1

$tmpDir = Join-Path ([IO.Path]::GetTempPath()) ("itsy-install-" + [Guid]::NewGuid().ToString('N'))
New-Item -ItemType Directory -Path $tmpDir -Force | Out-Null

try {
    $zipPath = Join-Path $tmpDir $assetName
    Write-Host "Downloading itsy $tag ($assetName)..."
    $prevProgress = $ProgressPreference
    $ProgressPreference = 'SilentlyContinue'
    try {
        Invoke-WebRequest -UseBasicParsing -Uri $assetUrl -Headers $headers -OutFile $zipPath
    } finally {
        $ProgressPreference = $prevProgress
    }

    if ($null -ne $sumsAsset -and -not [string]::IsNullOrEmpty($sumsAsset.browser_download_url)) {
        $sumsPath = Join-Path $tmpDir 'SHA256SUMS.txt'
        Invoke-WebRequest -UseBasicParsing -Uri $sumsAsset.browser_download_url -Headers $headers -OutFile $sumsPath
        $expectedHash = $null
        foreach ($line in (Get-Content -Path $sumsPath)) {
            $trimmed = $line.Trim()
            if ([string]::IsNullOrEmpty($trimmed)) { continue }
            $parts = $trimmed -split '\s+', 2
            if ($parts.Length -eq 2) {
                $candidateName = $parts[1].TrimStart('*')
                if ($candidateName -eq $assetName) {
                    $expectedHash = $parts[0].ToLowerInvariant()
                    break
                }
            }
        }
        if ([string]::IsNullOrEmpty($expectedHash)) {
            throw "SHA256SUMS.txt does not contain a checksum entry for $assetName."
        }
        $actualHash = (Get-FileHash -Path $zipPath -Algorithm SHA256).Hash.ToLowerInvariant()
        if ($actualHash -ne $expectedHash) {
            throw "SHA-256 checksum mismatch for $assetName (expected $expectedHash, got $actualHash)."
        }
        Write-Host 'Verified SHA-256 checksum.'
    }

    $extractDir = Join-Path $tmpDir 'extract'
    Expand-Archive -LiteralPath $zipPath -DestinationPath $extractDir -Force

    $binSrc = Get-ChildItem -Path $extractDir -Filter 'itsy.exe' -File -Recurse | Select-Object -First 1
    if ($null -eq $binSrc) {
        throw 'itsy.exe was not found inside the downloaded archive.'
    }

    New-Item -ItemType Directory -Path $InstallDir -Force | Out-Null
    $destExe = Join-Path $InstallDir 'itsy.exe'
    $stagedExe = Join-Path $InstallDir (".itsy.new.$PID.exe")
    $backupExe = Join-Path $InstallDir 'itsy.exe.old'

    Copy-Item -LiteralPath $binSrc.FullName -Destination $stagedExe -Force
    if (Test-Path -LiteralPath $backupExe) {
        Remove-Item -LiteralPath $backupExe -Force -ErrorAction SilentlyContinue
    }

    $movedOld = $false
    if (Test-Path -LiteralPath $destExe) {
        Move-Item -LiteralPath $destExe -Destination $backupExe -Force
        $movedOld = $true
    }
    try {
        Move-Item -LiteralPath $stagedExe -Destination $destExe -Force
    } catch {
        Remove-Item -LiteralPath $stagedExe -Force -ErrorAction SilentlyContinue
        if ($movedOld -and (Test-Path -LiteralPath $backupExe)) {
            Move-Item -LiteralPath $backupExe -Destination $destExe -Force -ErrorAction SilentlyContinue
        }
        throw
    }
    if (Test-Path -LiteralPath $backupExe) {
        Remove-Item -LiteralPath $backupExe -Force -ErrorAction SilentlyContinue
    }

    $installedVersion = (& $destExe --version).Trim()
    Write-Host "Installed $installedVersion to $destExe"

    if ($env:ITSY_NO_MODIFY_PATH -ne '1') {
        $normInstall = $InstallDir.TrimEnd('\', '/')
        $userPath = [Environment]::GetEnvironmentVariable('Path', 'User')
        $entries = @()
        if (-not [string]::IsNullOrEmpty($userPath)) {
            $entries = @($userPath -split ';' | Where-Object { -not [string]::IsNullOrWhiteSpace($_) })
        }
        $alreadyInUserPath = $false
        foreach ($entry in $entries) {
            if ($entry.TrimEnd('\', '/') -ieq $normInstall) {
                $alreadyInUserPath = $true
                break
            }
        }
        if (-not $alreadyInUserPath) {
            $newUserPath = if ($entries.Count -gt 0) {
                ($entries -join ';') + ';' + $InstallDir
            } else {
                $InstallDir
            }
            [Environment]::SetEnvironmentVariable('Path', $newUserPath, 'User')
            Write-Host "Added $InstallDir to your User PATH (open a new terminal if 'itsy' is not found)."
        }

        $sessionEntries = @($env:Path -split ';' | Where-Object { -not [string]::IsNullOrWhiteSpace($_) })
        $alreadyInSession = $false
        foreach ($entry in $sessionEntries) {
            if ($entry.TrimEnd('\', '/') -ieq $normInstall) {
                $alreadyInSession = $true
                break
            }
        }
        if (-not $alreadyInSession) {
            $env:Path = "$InstallDir;$env:Path"
        }
    }
} finally {
    if (Test-Path -LiteralPath $tmpDir) {
        Remove-Item -LiteralPath $tmpDir -Recurse -Force -ErrorAction SilentlyContinue
    }
}
