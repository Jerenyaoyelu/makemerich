# 启动飞书长连接 AI 量化机器人（无需公网 IP，支持手机飞书随时 @它 总结大盘/诊断个股/遥控跑数）
$RepoRoot = Split-Path -Parent $PSScriptRoot
$Py = "C:\Users\ASUS\AppData\Local\Programs\Python\Python311\python.exe"
$env:HTTP_PROXY=''; $env:HTTPS_PROXY=''; $env:ALL_PROXY=''
Set-Location $RepoRoot
Write-Host "正在启动 makemerich 飞书长连接 AI 量化机器人..." -ForegroundColor Cyan
& $Py -m src.bot.feishu_ai_bot
