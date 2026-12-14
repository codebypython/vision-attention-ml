$ErrorActionPreference = 'Stop'

$repoRoot = Split-Path -Parent $PSScriptRoot
$srcDocx  = Join-Path $repoRoot 'reports\ML_report_final.docx'
$outPdf   = Join-Path $repoRoot 'reports\ML_report_final.pdf'

if (-not (Test-Path $srcDocx)) {
    throw "DOCX not found: $srcDocx"
}

$word = New-Object -ComObject Word.Application
$word.Visible = $false
$word.DisplayAlerts = 0
$doc = $word.Documents.Open($srcDocx, $false, $true)
$pages = $doc.ComputeStatistics(2)
$doc.ExportAsFixedFormat($outPdf, 17)
$saveChanges = $false
$doc.Close([ref]$saveChanges)
$word.Quit()
Write-Output "WORD_COM_EXPORT_OK pages=$pages pdf_bytes=$((Get-Item $outPdf).Length)"
