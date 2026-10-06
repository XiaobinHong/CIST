$ErrorActionPreference = 'Stop'
$workspace = [IO.Path]::GetFullPath((Split-Path (Split-Path $PSScriptRoot -Parent) -Parent))
$project = Join-Path $workspace 'CIST'
$boundary = $workspace.TrimEnd('\') + '\'
$moves = @(
    @{ Source = 'GraphTopicQwen'; Destination = 'CIST\legacy\GraphTopicQwen' },
    @{ Source = 'manuscript'; Destination = 'CIST\manuscript' },
    @{ Source = 'paper_reading'; Destination = 'CIST\paper_reading' },
    @{ Source = 'research_proposals\20260929'; Destination = 'CIST\research_proposals\20260929' },
    @{ Source = 'research_proposals\20260930'; Destination = 'CIST\research_proposals\20260930' },
    @{ Source = 'research_proposals\20261001'; Destination = 'CIST\research_proposals\20261001' }
)
$papers = @('Graph4MM_2025_ICML.pdf', 'GraphVLM_2026_CVPR.pdf', 'Mario_2026_CVPR.pdf',
            'BRAIN-2026.pdf', 'CAMPA-2026.pdf', 'GraphSelect.pdf', 'RoleMAG.pdf')
foreach ($paper in $papers) {
    $moves += @{ Source = "references\$paper"; Destination = "CIST\references\$paper" }
}
$inventory = [Collections.Generic.List[object]]::new()
foreach ($move in $moves) {
    $source = [IO.Path]::GetFullPath((Join-Path $workspace $move.Source))
    $destination = [IO.Path]::GetFullPath((Join-Path $workspace $move.Destination))
    if (!$source.StartsWith($boundary, [StringComparison]::OrdinalIgnoreCase) -or
        !$destination.StartsWith($boundary, [StringComparison]::OrdinalIgnoreCase)) {
        throw "Path outside workspace: $source -> $destination"
    }
    if (!(Test-Path -LiteralPath $source)) { throw "Missing source: $source" }
    if (Test-Path -LiteralPath $destination) { throw "Destination already exists: $destination" }
    $item = Get-Item -LiteralPath $source
    $files = if ($item.PSIsContainer) { Get-ChildItem -LiteralPath $source -Recurse -File -Force } else { @($item) }
    foreach ($file in $files) {
        $suffix = if ($item.PSIsContainer) { $file.FullName.Substring($source.Length).TrimStart('\') } else { '' }
        $target = if ($suffix) { Join-Path $destination $suffix } else { $destination }
        $inventory.Add([pscustomobject]@{ Source = $file.FullName; Destination = $target;
                                         Length = $file.Length; SHA256 = (Get-FileHash -LiteralPath $file.FullName -Algorithm SHA256).Hash })
    }
}
New-Item -ItemType Directory -Path (Join-Path $project 'reports') -Force | Out-Null
$manifest = Join-Path $project 'reports\local_migration_20261005.json'
@{ Status = 'planned'; Workspace = $workspace; Moves = $moves; Files = @($inventory.ToArray()) } |
    ConvertTo-Json -Depth 8 | Set-Content -LiteralPath $manifest -Encoding utf8
foreach ($move in $moves) {
    $source = [IO.Path]::GetFullPath((Join-Path $workspace $move.Source))
    $destination = [IO.Path]::GetFullPath((Join-Path $workspace $move.Destination))
    New-Item -ItemType Directory -Path (Split-Path $destination -Parent) -Force | Out-Null
    Move-Item -LiteralPath $source -Destination $destination
}
foreach ($file in $inventory) {
    if (!(Test-Path -LiteralPath $file.Destination)) { throw "Moved file missing: $($file.Destination)" }
    if ((Get-FileHash -LiteralPath $file.Destination -Algorithm SHA256).Hash -ne $file.SHA256) {
        throw "File changed during move: $($file.Destination)"
    }
}
$archiveMoves = [Collections.Generic.List[object]]::new()
$latex = Join-Path $project 'manuscript\cvpr2026'
$extensions = @('.aux', '.bbl', '.blg', '.brf', '.dvi', '.fdb_latexmk', '.fls', '.log',
                '.out', '.tmp', '.xref', '.4tc', '.4ct')
foreach ($file in Get-ChildItem -LiteralPath $latex -File -Force) {
    $category = if ($extensions -contains $file.Extension) { 'latex_build' }
                elseif ($file.Extension -eq '.png' -and $file.Name -match 'page') { 'rendered_pages' }
                else { $null }
    if (!$category) { continue }
    $destination = [IO.Path]::GetFullPath((Join-Path $project "archive\20261005\$category\$($file.Name)"))
    if (!$destination.StartsWith($boundary, [StringComparison]::OrdinalIgnoreCase)) { throw 'Unsafe archive target' }
    if (Test-Path -LiteralPath $destination) { throw "Archive destination already exists: $destination" }
    $hash = (Get-FileHash -LiteralPath $file.FullName -Algorithm SHA256).Hash
    New-Item -ItemType Directory -Path (Split-Path $destination -Parent) -Force | Out-Null
    Move-Item -LiteralPath $file.FullName -Destination $destination
    if ((Get-FileHash -LiteralPath $destination -Algorithm SHA256).Hash -ne $hash) { throw 'Archive content changed' }
    $archiveMoves.Add([pscustomobject]@{ Source = $file.FullName; Destination = $destination; SHA256 = $hash })
}
$record = @{ Status = 'moved_and_hash_verified'; Workspace = $workspace; Moves = $moves;
             FileCount = $inventory.Count; Files = @($inventory.ToArray());
             ArchivedCount = $archiveMoves.Count; ArchivedFiles = @($archiveMoves.ToArray());
             DeletedFiles = 0 }
$record | ConvertTo-Json -Depth 8 | Set-Content -LiteralPath $manifest -Encoding utf8
[pscustomobject]@{ MovedFiles = $inventory.Count; ArchivedFiles = $archiveMoves.Count; DeletedFiles = 0; Manifest = $manifest }
