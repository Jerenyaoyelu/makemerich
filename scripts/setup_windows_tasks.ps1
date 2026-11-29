# makemerich v2 — 一键注册 Windows 任务计划程序（全自动静默运行，零黑框弹窗）
# 可直接双击根目录的 一键注册自动任务.bat 运行

$ErrorActionPreference = "Stop"
$RepoRoot = Split-Path -Parent $PSScriptRoot

# 优先解析真实 Python 3.11（严禁命中 Microsoft Store WindowsApps 假存根！）
$Candidates = @(
    "C:\Users\ASUS\AppData\Local\Programs\Python\Python311\python.exe",
    "C:\Users\ASUS\AppData\Local\Programs\Python\Python312\python.exe",
    "C:\Python311\python.exe"
)
$CmdPy = (Get-Command python -ErrorAction SilentlyContinue).Source
if ($CmdPy -and ($CmdPy -notlike "*WindowsApps*")) {
    $Candidates = @($CmdPy) + $Candidates
}
$PyExe = $null
foreach ($cand in $Candidates) {
    if ($cand -and (Test-Path $cand)) {
        & $cand -c "import pandas, lark_oapi" 2>$null
        if ($LASTEXITCODE -eq 0) {
            $PyExe = $cand
            break
        }
    }
}
if (-not $PyExe) {
    throw "未找到安装了 pandas 与 lark_oapi 的有效 Python 解释器（已自动跳过 WindowsApps 假存根）！"
}
$PyW = Join-Path (Split-Path -Parent $PyExe) "pythonw.exe"
if (-not (Test-Path $PyW)) { $PyW = $PyExe }

Write-Host "Verified Python interpreter: $PyExe" -ForegroundColor Green
Write-Host "Using silent runner:        $PyW" -ForegroundColor DarkGray

$Tasks = @(
    @{ Name = "MakeMeRich_1535_PostClose";    Time = "15:35"; Args = "-m src.jobs.job_post_close";                Days = "Monday","Tuesday","Wednesday","Thursday","Friday"; CatchUp = $true },
    @{ Name = "MakeMeRich_1815_Evening";      Time = "18:15"; Args = "-m src.jobs.job_evening_enrich";            Days = "Monday","Tuesday","Wednesday","Thursday","Friday"; CatchUp = $true },
    @{ Name = "MakeMeRich_0845_PreMarket";    Time = "08:45"; Args = "-m src.jobs.job_pre_market";                Days = "Monday","Tuesday","Wednesday","Thursday","Friday"; CatchUp = $true },
    @{ Name = "MakeMeRich_0925_Auction";      Time = "09:25"; Args = "-m src.jobs.job_auction_0925 --delay-sec 15"; Days = "Monday","Tuesday","Wednesday","Thursday","Friday"; CatchUp = $false },
    @{ Name = "MakeMeRich_Weekly_HoldersSync";Time = "20:00"; Args = "-m src.jobs.job_weekly_sync";               Days = "Sunday"; CatchUp = $true }
)

foreach ($t in $Tasks) {
    $action = New-ScheduledTaskAction -Execute $PyW -Argument $t.Args -WorkingDirectory $RepoRoot
    $trigger = New-ScheduledTaskTrigger -Weekly -DaysOfWeek $t.Days -At $t.Time
    if ($t.CatchUp) {
        $settings = New-ScheduledTaskSettingsSet -StartWhenAvailable -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries -MultipleInstances IgnoreNew
    } else {
        # 09:25 竞价严禁休眠唤醒后错时补跑，避免拿 10:45 盘中价当竞价推送！
        $settings = New-ScheduledTaskSettingsSet -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries -MultipleInstances IgnoreNew
    }
    Register-ScheduledTask -TaskName $t.Name -Action $action -Trigger $trigger -Settings $settings -Force | Out-Null
    Write-Host "[OK] Registered $($t.Name) at $($t.Time) ($($t.Days -join ','))" -ForegroundColor Green
}

# 开机登录延迟 30 秒静默启动（等 Wi-Fi 连稳），防双开 + 异常自重启
$BootDaemons = @(
    @{ Name = "MakeMeRich_AutoStart_Web";       Args = "-m streamlit run app/main.py --server.port 8501 --server.headless true --browser.gatherUsageStats false" },
    @{ Name = "MakeMeRich_AutoStart_FeishuBot"; Args = "-m src.bot.feishu_ai_bot" }
)
foreach ($d in $BootDaemons) {
    $action = New-ScheduledTaskAction -Execute $PyW -Argument $d.Args -WorkingDirectory $RepoRoot
    $trigger = New-ScheduledTaskTrigger -AtLogOn
    $trigger.Delay = "PT30S"
    $settings = New-ScheduledTaskSettingsSet -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries -RestartCount 5 -RestartInterval (New-TimeSpan -Minutes 2) -ExecutionTimeLimit (New-TimeSpan -Days 365) -MultipleInstances IgnoreNew
    Register-ScheduledTask -TaskName $d.Name -Action $action -Trigger $trigger -Settings $settings -Force | Out-Null
    Write-Host "[OK] Registered AutoStart $($d.Name) (AtLogOn + 30s delay, silent)" -ForegroundColor Yellow
}

Write-Host "`n全部 7 个任务（5 定时 + 2 开机静默自启）注册完毕！" -ForegroundColor Cyan
