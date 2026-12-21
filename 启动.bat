@echo off
chcp 65001 >nul
title 手写数字识别
cd /d "%~dp0"
setlocal EnableExtensions

echo ================================================
echo   手写数字识别 · 正在启动
echo ================================================
echo.

REM 1. 找一个能用的 Python：优先项目里的 .venv，其次系统 python
set "PY="
if exist ".venv\Scripts\python.exe" (
    set "PY=.venv\Scripts\python.exe"
    echo 使用虚拟环境：.venv
) else (
    where python >nul 2>nul
    if not errorlevel 1 (
        set "PY=python"
        echo 使用系统 Python
    )
)
if not defined PY (
    echo [错误] 没找到 Python。请先安装 Python 3.10 或更高版本。
    echo        下载地址：https://www.python.org/downloads/
    echo        安装时请勾选 "Add python.exe to PATH"。
    echo.
    pause
    exit /b 1
)

REM 2. 检查依赖是否齐全，缺了就自动装
"%PY%" -c "import streamlit, torch" >nul 2>nul
if errorlevel 1 (
    echo.
    echo [提示] 检测到依赖缺失，正在自动安装（第一次需要几分钟，请耐心等待）...
    echo.
    "%PY%" -m pip install -r requirements.txt -i https://pypi.tuna.tsinghua.edu.cn/simple
    if errorlevel 1 (
        echo.
        echo [错误] 安装失败。请把上面的报错信息截图发给同学或老师。
        echo.
        pause
        exit /b 1
    )
)

REM 3. 启动网页应用
echo.
echo [完成] 依赖已就绪，正在启动……
echo        浏览器会自动打开，如果没有请手动访问：http://localhost:8501
echo.
echo        ^>^>^> 关闭这个窗口 = 停止程序 ^<^<^<
echo.

"%PY%" -m streamlit run app.py --server.headless false

REM 程序异常退出时别让窗口一闪而过
echo.
echo 程序已退出，按任意键关闭窗口。
pause >nul
endlocal
