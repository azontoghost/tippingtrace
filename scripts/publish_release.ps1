param(
    [Parameter(Mandatory = $true)]
    [string]$RepoUrl,
    [string]$Tag = "v2.1.0"
)

$ErrorActionPreference = "Stop"

# 1. Verify clean code-only tree on main and tag
$badMain = git ls-tree -r --name-only main | Where-Object {
    $_ -match '^(paper|docs|submission|outputs|data/empirical)/|\.(pdf|tex|bib|dta|parquet|png|log|whl|tar\.gz)$'
}
if ($badMain) {
    Write-Error "Blocked non-code files on main: $($badMain -join ', ')"
    exit 1
}

$badTag = git ls-tree -r --name-only $Tag | Where-Object {
    $_ -match '^(paper|docs|submission|outputs|data/empirical)/|\.(pdf|tex|bib|dta|parquet|png|log|whl|tar\.gz)$'
}
if ($badTag) {
    Write-Error "Blocked non-code files on tag ${Tag}: $($badTag -join ', ')"
    exit 1
}

# 2. Configure origin and push ONLY main + release tag (never local-full-archive)
$existing = git remote
if ($existing -contains "origin") {
    git remote set-url origin $RepoUrl
} else {
    git remote add origin $RepoUrl
}

git push -u origin main
git push origin $Tag

Write-Host ""
Write-Host "Code-only push complete (main + $Tag)." -ForegroundColor Green
Write-Host "Next steps:"
Write-Host "  1. Enable Zenodo GitHub integration to mint a permanent DOI for $Tag."
Write-Host "  2. Enable GitHub Pages (Settings -> Pages -> GitHub Actions) to publish website/."
Write-Host "  3. Publish Python wheel/sdist: twine upload outputs/dist/pytippingtrace-2.1.0*"
Write-Host "  4. Submit EMS packet from paper/ems_submission/ to https://www.editorialmanager.com/envsoft/"
