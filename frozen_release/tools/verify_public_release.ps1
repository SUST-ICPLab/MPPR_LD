param(
    [string]$Root = (Split-Path -Parent $PSScriptRoot)
)

$ErrorActionPreference = 'Stop'
$releaseRoot = [System.IO.Path]::GetFullPath($Root)
if (-not (Test-Path -LiteralPath $releaseRoot -PathType Container)) {
    throw "Release root does not exist: $releaseRoot"
}

$files = @(Get-ChildItem -LiteralPath $releaseRoot -Recurse -File)
$forbiddenExtensions = @(
    '.pt', '.pth', '.ckpt', '.nii', '.gz', '.npz', '.npy',
    '.png', '.jpg', '.jpeg', '.gif', '.dcm'
)
$forbidden = @($files | Where-Object {
    $name = $_.Name.ToLowerInvariant()
    ($forbiddenExtensions -contains $_.Extension.ToLowerInvariant()) -or
        $name.EndsWith('.nii.gz')
})
$oversized = @($files | Where-Object { $_.Length -gt 10MB })

$textExtensions = @(
    '.py', '.sh', '.ps1', '.md', '.txt', '.json', '.yaml', '.yml',
    '.toml', '.cfg', '.ini', '.csv'
)
$identityPatterns = @(
    '(?i)[A-Z]:[\\/]Users[\\/][^\\/\s]+',
    ('(?i)/' + 'Users/' + '[^/\s]+'),
    ('(?i)/' + 'home/' + '[^/\s]+')
)
$credentialPatterns = @(
    'AKIA[0-9A-Z]{16}',
    'ASIA[0-9A-Z]{16}',
    'github_pat_[A-Za-z0-9_]{20,}',
    'gh[pousr]_[A-Za-z0-9_]{20,}',
    'sk-[A-Za-z0-9_-]{20,}',
    '-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----'
)

$identityHits = [System.Collections.Generic.List[string]]::new()
$credentialHits = [System.Collections.Generic.List[string]]::new()
$invalidJson = [System.Collections.Generic.List[string]]::new()
foreach ($file in $files) {
    $relative = $file.FullName.Substring($releaseRoot.Length).TrimStart('\').Replace('\', '/')
    if ($textExtensions -contains $file.Extension.ToLowerInvariant()) {
        $text = [System.IO.File]::ReadAllText($file.FullName)
        foreach ($pattern in $identityPatterns) {
            if ($text -match $pattern) {
                $identityHits.Add($relative)
                break
            }
        }
        foreach ($pattern in $credentialPatterns) {
            if ($text -match $pattern) {
                $credentialHits.Add($relative)
                break
            }
        }
    }
    if ($file.Extension.ToLowerInvariant() -eq '.json') {
        try {
            [void]([System.IO.File]::ReadAllText($file.FullName) | ConvertFrom-Json)
        }
        catch {
            $invalidJson.Add($relative)
        }
    }
}

$result = [ordered]@{
    status = if (
        $forbidden.Count -eq 0 -and
        $oversized.Count -eq 0 -and
        $identityHits.Count -eq 0 -and
        $credentialHits.Count -eq 0 -and
        $invalidJson.Count -eq 0
    ) { 'PASS_PUBLIC_RELEASE_VERIFICATION' } else { 'FAIL_PUBLIC_RELEASE_VERIFICATION' }
    file_count = $files.Count
    total_bytes = ($files | Measure-Object Length -Sum).Sum
    forbidden_binary_files = @($forbidden | ForEach-Object { $_.FullName.Substring($releaseRoot.Length).TrimStart('\').Replace('\', '/') })
    oversized_files = @($oversized | ForEach-Object { $_.FullName.Substring($releaseRoot.Length).TrimStart('\').Replace('\', '/') })
    identity_path_files = @($identityHits | Sort-Object -Unique)
    credential_files = @($credentialHits | Sort-Object -Unique)
    invalid_json_files = @($invalidJson | Sort-Object -Unique)
}

$result | ConvertTo-Json -Depth 5
if ($result.status -ne 'PASS_PUBLIC_RELEASE_VERIFICATION') {
    exit 1
}
