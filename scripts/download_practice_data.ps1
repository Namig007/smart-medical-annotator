$ErrorActionPreference = "Stop"

$projectRoot = Split-Path -Parent $PSScriptRoot
$datasetRoot = Join-Path $projectRoot "dataset"
$imageDirectory = Join-Path $datasetRoot "images"
$leftMaskDirectory = Join-Path $datasetRoot "reference_masks\left"
$rightMaskDirectory = Join-Path $datasetRoot "reference_masks\right"
$manualMaskDirectory = Join-Path $datasetRoot "manual_masks"

$caseNames = @(
    "MCUCXR_0001_0.png",
    "MCUCXR_0002_0.png",
    "MCUCXR_0003_0.png",
    "MCUCXR_0004_0.png",
    "MCUCXR_0005_0.png"
)

$baseUrl = "https://data.lhncbc.nlm.nih.gov/public/Tuberculosis-Chest-X-ray-Datasets/Montgomery-County-CXR-Set/MontgomerySet"

New-Item -ItemType Directory -Force -Path $imageDirectory | Out-Null
New-Item -ItemType Directory -Force -Path $leftMaskDirectory | Out-Null
New-Item -ItemType Directory -Force -Path $rightMaskDirectory | Out-Null
New-Item -ItemType Directory -Force -Path $manualMaskDirectory | Out-Null

foreach ($caseName in $caseNames) {
    $downloads = @(
        @("$baseUrl/CXR_png/$caseName", (Join-Path $imageDirectory $caseName)),
        @("$baseUrl/ManualMask/leftMask/$caseName", (Join-Path $leftMaskDirectory $caseName)),
        @("$baseUrl/ManualMask/rightMask/$caseName", (Join-Path $rightMaskDirectory $caseName))
    )

    foreach ($download in $downloads) {
        $url = $download[0]
        $destination = $download[1]

        if (-not (Test-Path -LiteralPath $destination)) {
            Write-Host "Downloading $url"
            Invoke-WebRequest -Uri $url -OutFile $destination
        }
    }
}

Write-Host "Downloaded five images and ten reference masks."
