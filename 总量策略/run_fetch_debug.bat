@echo off
setlocal
echo === Running run_tushare_daily_fetch.py (DEBUG) ===
echo Reminder: 确保已安装依赖并配置好 TuShare token (.tushare_token 或 TUSHARE_TOKEN 环境变量)
echo.

python run_tushare_daily_fetch.py --log-level DEBUG %*
set "code=%errorlevel%"
echo.

if not "%code%"=="0" (
    echo Script failed with exit code %code%.
) else (
    echo Script completed successfully.
)

echo.
pause
