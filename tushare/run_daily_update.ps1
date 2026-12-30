# 用于每日调度 TuShare 数据更新的 PowerShell 脚本。

[CmdletBinding()]
param(
    [string]$PythonPath = "C:\Users\alan\miniconda3\python.exe",
    [string]$RepoPath = "D:\交易系统V0.73-20251020",
    [double]$MinInterval = 0.2,
    [int]$Workers = 3,
    [switch]$UpdateIntraday,
    [string]$IntradayFreq = "1min",
    [string]$LogDir = "logs"
)

Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

if (-not (Test-Path $PythonPath)) {
    throw "指定的 Python 路径不存在：$PythonPath"
}

if (-not (Test-Path $RepoPath)) {
    throw "指定的仓库路径不存在：$RepoPath"
}

Push-Location $RepoPath
try {
    $logRoot = Resolve-Path $LogDir
} catch {
    $logRoot = Join-Path (Resolve-Path ".") $LogDir
    New-Item -ItemType Directory -Path $logRoot -Force | Out-Null
}

$timestamp = Get-Date -Format "yyyyMMdd_HHmmss"
$logFile = Join-Path $logRoot "tushare_daily_$timestamp.log"

Write-Host "[$(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')] 开始更新日线数据..." -ForegroundColor Cyan
$dailyArgs = @(
    "-m", "tushare.update_tushare_data", "daily",
    "--workers", $Workers,
    "--min-interval", $MinInterval
)

& $PythonPath @dailyArgs 2>&1 | Tee-Object -FilePath $logFile
Write-Host "日线数据更新完成，日志已保存至 $logFile" -ForegroundColor Green

if ($UpdateIntraday.IsPresent) {
    $logFileIntraday = Join-Path $logRoot "tushare_intraday_$timestamp.log"
    Write-Host "[$(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')] 开始更新分钟数据..." -ForegroundColor Cyan
    $intradayArgs = @(
        "-m", "tushare.update_tushare_data", "intraday",
        "--freq", $IntradayFreq
    )
    & $PythonPath @intradayArgs 2>&1 | Tee-Object -FilePath $logFileIntraday
    Write-Host "分钟数据更新完成，日志已保存至 $logFileIntraday" -ForegroundColor Green
}

Pop-Location
