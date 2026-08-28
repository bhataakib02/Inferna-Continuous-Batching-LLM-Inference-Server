# demo_burst.ps1 — Fire 20 concurrent requests at Inferna to demonstrate continuous batching.
# Usage: .\scripts\demo_burst.ps1 [-BaseUrl <url>] [-ApiKey <key>]
#
# Defaults:
#   BaseUrl = http://localhost:8000
#   ApiKey  = $env:INFERNA_API_KEY or "demo"

[CmdletBinding()]
param(
    [string]$BaseUrl = "http://localhost:8000",
    [string]$ApiKey = $(if ($env:INFERNA_API_KEY) { $env:INFERNA_API_KEY } else { "demo" })
)

$ErrorActionPreference = "Stop"

$Endpoint = "$BaseUrl/generate"
$NumRequests = 20

$Prompts = @(
    "The capital of France is"
    "Explain quantum computing in one sentence:"
    "Write a haiku about servers:"
    "The largest ocean on Earth is"
    "def fibonacci(n):"
    "Translate to Spanish: Hello, world"
    "What is continuous batching?"
    "The speed of light is approximately"
    "In machine learning, overfitting means"
    "A linked list differs from an array because"
    "The year the Internet was invented:"
    "Explain the CAP theorem briefly:"
    "What causes a segmentation fault?"
    "The chemical formula for water is"
    "Name three sorting algorithms:"
    "What is a transformer model?"
    "The boiling point of water in Celsius is"
    "Explain TCP vs UDP in one line:"
    "What does GPU stand for?"
    "The first programming language was"
)

Write-Host "=============================================="
Write-Host " Inferna Demo Burst - $NumRequests Concurrent Requests"
Write-Host "=============================================="
Write-Host "Endpoint: $Endpoint"
Write-Host "API Key:  $($ApiKey.Substring(0, [Math]::Min(4, $ApiKey.Length)))****"
Write-Host ""
Write-Host "Launching $NumRequests requests in parallel..."
Write-Host ""

$Stopwatch = [System.Diagnostics.Stopwatch]::StartNew()

# Create script block for parallel execution
$ScriptBlock = {
    param($Url, $Key, $Prompt, $Index)

    $Headers = @{
        "Authorization" = "Bearer $Key"
        "Content-Type"  = "application/json"
    }

    $Body = @{
        prompt     = $Prompt
        max_tokens = 32
    } | ConvertTo-Json

    $RequestWatch = [System.Diagnostics.Stopwatch]::StartNew()

    try {
        $Response = Invoke-RestMethod -Uri $Url -Method Post -Headers $Headers -Body $Body -TimeoutSec 60
        $RequestWatch.Stop()
        [PSCustomObject]@{
            Index   = $Index
            Success = $true
            Latency = $RequestWatch.Elapsed.TotalSeconds
            Output  = if ($Response.text) { $Response.text.Substring(0, [Math]::Min(50, $Response.text.Length)) } else { "(no text)" }
        }
    }
    catch {
        $RequestWatch.Stop()
        [PSCustomObject]@{
            Index   = $Index
            Success = $false
            Latency = $RequestWatch.Elapsed.TotalSeconds
            Output  = $_.Exception.Message.Substring(0, [Math]::Min(80, $_.Exception.Message.Length))
        }
    }
}

# Launch all requests as parallel jobs
$Jobs = @()
for ($i = 0; $i -lt $NumRequests; $i++) {
    $Jobs += Start-Job -ScriptBlock $ScriptBlock -ArgumentList $Endpoint, $ApiKey, $Prompts[$i], ($i + 1)
}

# Wait for all jobs to complete
$Results = $Jobs | Wait-Job | Receive-Job
$Jobs | Remove-Job -Force

$Stopwatch.Stop()

Write-Host "----------------------------------------------"
Write-Host " Results"
Write-Host "----------------------------------------------"
Write-Host "Total wall-clock time: $([Math]::Round($Stopwatch.Elapsed.TotalMilliseconds)) ms"
Write-Host "Requests sent:         $NumRequests"

$Failures = ($Results | Where-Object { -not $_.Success }).Count
Write-Host "Failures:              $Failures"
Write-Host ""

# Show individual response times
Write-Host "Per-request latencies:"
$Results | Sort-Object Index | ForEach-Object {
    $Status = if ($_.Success) { "OK" } else { "FAIL" }
    Write-Host ("  Request {0,2}: {1:F3} s [{2}]" -f $_.Index, $_.Latency, $Status)
}

Write-Host ""

# Summary statistics
$Latencies = $Results | Where-Object { $_.Success } | Select-Object -ExpandProperty Latency | Sort-Object
if ($Latencies.Count -gt 0) {
    $Avg = ($Latencies | Measure-Object -Average).Average
    $P50 = $Latencies[[Math]::Floor($Latencies.Count * 0.5)]
    $P99 = $Latencies[[Math]::Floor($Latencies.Count * 0.99)]
    Write-Host ("Latency stats:  avg={0:F3}s  p50={1:F3}s  p99={2:F3}s" -f $Avg, $P50, $P99)
    Write-Host ""
}

Write-Host "Key insight: With continuous batching, all $NumRequests requests"
Write-Host "are served concurrently - check Grafana for batch_size and GPU util."
Write-Host "=============================================="
