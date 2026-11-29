@echo off
chcp 65001 >nul
:: 直接提权运行纯英文路径的 PowerShell 脚本，彻底避免中文文件名 UAC 提权乱码
set "PS_SCRIPT=%~dp0scripts\setup_windows_tasks.ps1"
net session >nul 2>&1
if %errorlevel% neq 0 (
    powershell -NoProfile -Command "Start-Process powershell -Verb RunAs -ArgumentList @('-NoProfile','-ExecutionPolicy','Bypass','-NoExit','-File','%PS_SCRIPT%')"
    exit /b
)
powershell -NoProfile -ExecutionPolicy Bypass -File "%PS_SCRIPT%"
echo.
pause
