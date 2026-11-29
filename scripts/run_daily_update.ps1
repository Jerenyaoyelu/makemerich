# makemerich v2 — 手动一键每日盘后更新脚本
# 用法：在交易日 15:35 之后双击或在 PowerShell 运行 .\scripts\run_daily_update.ps1

$ErrorActionPreference = "Stop"
$RepoRoot = Split-Path -Parent $PSScriptRoot
$Py = "C:\Users\ASUS\AppData\Local\Programs\Python\Python311\python.exe"

Set-Location $RepoRoot
Write-Host "[1/3] 15:35 盘后快扫（更新全市场日线增量 + 涨停池 + 情绪周期 + 作战卡）..." -ForegroundColor Cyan
& $Py -m src.jobs.job_post_close

Write-Host "[2/3] 18:15 龙虎榜与晚间负面公告排雷..." -ForegroundColor Cyan
& $Py -m src.jobs.job_evening_enrich

Write-Host "[3/3] 冻结明日 09:25 竞价监控白名单..." -ForegroundColor Cyan
& $Py -m src.jobs.job_pre_market

Write-Host "每日数据更新完成！请刷新浏览器 http://localhost:8501 查看今日作战卡。" -ForegroundColor Green
