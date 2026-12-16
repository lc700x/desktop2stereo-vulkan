param(
    [Parameter(Mandatory = $true)][string]$OutputDirectory,
    [string]$StopFile = "",
    [int]$DurationSeconds = 0,
    [int]$IntervalMs = 2500,
    [double]$BlackLumaThreshold = 4.0,
    [double]$NearBlackRatioThreshold = 0.95
)

# Monitor a GPU validation run for driver loss, TDR/WER events, and black screen.
# Usage:
#   powershell -NoProfile -ExecutionPolicy Bypass -File scripts/tools/monitor_gpu_run.ps1 `
#     -OutputDirectory outputs/validate -StopFile outputs/validate/stop.flag
#   powershell -NoProfile -ExecutionPolicy Bypass -File scripts/tools/monitor_gpu_run.ps1 `
#     -OutputDirectory outputs/validate -DurationSeconds 60

$ErrorActionPreference = "SilentlyContinue"
New-Item -ItemType Directory -Force -Path $OutputDirectory | Out-Null
$log = Join-Path $OutputDirectory "gpu_monitor.log"
$eventsLog = Join-Path $OutputDirectory "gpu_events.log"
$start = Get-Date
$deadline = if ($DurationSeconds -gt 0) { $start.AddSeconds($DurationSeconds) } else { $null }
$seenEvents = New-Object 'System.Collections.Generic.HashSet[long]'
Add-Type -AssemblyName System.Drawing
Add-Type -AssemblyName System.Windows.Forms

function Write-MonitorLog {
    param([string]$Message)
    Add-Content -LiteralPath $log -Value ("{0} {1}" -f (Get-Date).ToString("yyyy-MM-dd HH:mm:ss.fff"), $Message) -Encoding utf8
}

Write-MonitorLog ("monitor_started pid=$PID duration_s=$DurationSeconds interval_ms=$IntervalMs")
$controllers = Get-CimInstance Win32_VideoController | Select-Object -ExpandProperty Name
foreach ($name in @($controllers)) {
    Write-MonitorLog "gpu_inventory $name"
}
$nvidiaSmi = Get-Command nvidia-smi -ErrorAction SilentlyContinue
if ($null -eq $nvidiaSmi) {
    Write-MonitorLog "nvidia_smi_unavailable"
}
$screenCaptureAvailable = $true

while ($true) {
    if ($StopFile -and (Test-Path -LiteralPath $StopFile)) { break }
    if ($deadline -and (Get-Date) -ge $deadline) { break }

    if ($null -ne $nvidiaSmi) {
        $smiText = (& $nvidiaSmi.Source --query-gpu=name,utilization.gpu,memory.used,memory.total,temperature.gpu,power.draw --format=csv,noheader 2>&1 | Out-String).Trim()
        $smiRc = $LASTEXITCODE
        $smiLine = ($smiText -replace "`r?`n", " | ")
        Write-MonitorLog ("smi rc={0} {1}" -f $smiRc, $smiLine)
        if ($smiRc -ne 0 -or $smiLine -match "GPU is lost|No devices were found|Unable to determine|GPU has fallen off") {
            Write-MonitorLog "ALERT_GPU_LOST $smiLine"
        }
    }

    if ($screenCaptureAvailable) {
        try {
            $bounds = [System.Windows.Forms.Screen]::PrimaryScreen.Bounds
            if ($bounds.Width -gt 0 -and $bounds.Height -gt 0) {
                $bmp = New-Object System.Drawing.Bitmap $bounds.Width, $bounds.Height
                $graphics = [System.Drawing.Graphics]::FromImage($bmp)
                $graphics.CopyFromScreen($bounds.Location, [System.Drawing.Point]::Empty, $bounds.Size)
                $sum = 0.0
                $nearBlack = 0
                $samples = 0
                for ($x = 0; $x -lt 32; $x++) {
                    for ($y = 0; $y -lt 18; $y++) {
                        $px = $bmp.GetPixel([int](($x + 0.5) * $bounds.Width / 32), [int](($y + 0.5) * $bounds.Height / 18))
                        $luma = 0.299 * $px.R + 0.587 * $px.G + 0.114 * $px.B
                        $sum += $luma
                        if ($luma -lt 8) { $nearBlack++ }
                        $samples++
                    }
                }
                $avg = $sum / $samples
                $ratio = $nearBlack / $samples
                Write-MonitorLog ("screen avg={0:N1} near_black={1:P0}" -f $avg, $ratio)
                if ($avg -lt $BlackLumaThreshold -or $ratio -gt $NearBlackRatioThreshold) {
                    Write-MonitorLog ("ALERT_SCREEN_BLACK avg={0:N1} near_black={1:P0}" -f $avg, $ratio)
                }
                $graphics.Dispose()
                $bmp.Dispose()
            }
        } catch {
            Write-MonitorLog "screen_capture_error $($_.Exception.Message)"
            $screenCaptureAvailable = $false
        }
    }

    foreach ($logName in @("System", "Application")) {
        try {
            $events = Get-WinEvent -FilterHashtable @{ LogName = $logName; StartTime = $start } -ErrorAction SilentlyContinue
            foreach ($ev in $events) {
                $recordId = [long]$ev.RecordId
                if ($seenEvents.Contains($recordId)) { continue }
                $seenEvents.Add($recordId) | Out-Null
                $message = ($ev.Message -replace "`r?`n", " ")
                $provider = [string]$ev.ProviderName
                $interestingMessage = $message -match "GPU is lost|LiveKernelEvent|BlueScreen|nvlddmkm|amdkmdag|amdwddmg|TDR|WATCHDOG|stopped responding|No devices were found|DXGI_ERROR_DEVICE_REMOVED|WHEA|Bugcheck"
                $interestingProvider = ($provider -match "nvlddmkm|amdkmdag|amdwddmg|Display|Dxgkrnl|Windows Error Reporting") -and ($ev.Id -in @(1, 41, 43, 117, 141, 4101, 4102, 1001))
                if ($interestingMessage -or $interestingProvider) {
                    $short = $message.Substring(0, [Math]::Min(700, $message.Length))
                    $line = "EVENT $logName id=$($ev.Id) provider=$provider time=$($ev.TimeCreated.ToString('HH:mm:ss.fff')) $short"
                    Write-MonitorLog $line
                    Add-Content -LiteralPath $eventsLog -Value $line -Encoding utf8
                }
            }
        } catch {
        }
    }

    Start-Sleep -Milliseconds $IntervalMs
}

$alerts = @(Select-String -LiteralPath $log -Pattern "ALERT_" -ErrorAction SilentlyContinue).Count
Write-MonitorLog "monitor_stopped alerts=$alerts"
