Write-Host "🔍 Scanning working directory for files >100MB..."
Get-ChildItem -Recurse -File | Where-Object { $_.Length -gt 100MB } |
    Select-Object @{Name="Size(MB)";Expression={[math]::Round($_.Length/1MB,2)}}, FullName

Write-Host "`n🔍 Scanning Git history for files >100MB..."
git rev-list --objects --all |\
  ForEach-Object {
    $parts = $_ -split " "
    $hash = $parts[0]
    $path = $parts[1]
    $info = git cat-file -s $hash 2>$null
    if ($info -gt 100MB) {
      [PSCustomObject]@{
        "Size(MB)" = [math]::Round($info/1MB,2)
        "File"     = $path
      }
    }
  } | Sort-Object "Size(MB)" -Descending
