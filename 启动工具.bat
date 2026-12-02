@echo off
chcp 65001 >nul
cd /d %~dp0
title 随钻数据处理工具

where python >nul 2>nul
if errorlevel 1 (
  echo [错误] 未找到 Python，请先安装 Python 3.10+ 并勾选 Add to PATH。
  pause
  exit /b 1
)

python -c "import streamlit" 2>nul
if errorlevel 1 (
  echo 首次运行，安装依赖...
  python -m pip install -r requirements.txt -i https://pypi.tuna.tsinghua.edu.cn/simple
  if errorlevel 1 (
    echo [错误] 依赖安装失败，请检查网络后重试，或手动执行:
    echo   python -m pip install -r requirements.txt
    pause
    exit /b 1
  )
)

set PORT=8501
echo 启动随钻数据处理工具（端口 %PORT%）...
:: 不使用 --server.headless，由 streamlit 自己在服务就绪后打开浏览器
start /min "drill-tool" cmd /c "streamlit run gui\streamlit_app.py --server.port %PORT%"

:: 等待端口就绪（最多 60 秒）——就绪后 streamlit 会自动打开默认浏览器
powershell -NoProfile -Command "for ($i=0; $i -lt 60; $i++) { try { $c = New-Object System.Net.Sockets.TcpClient('127.0.0.1', %PORT%); if ($c.Connected) { $c.Close(); exit 0 } } catch {}; Start-Sleep 1 }; exit 1"
if errorlevel 1 (
  echo [错误] 服务 60 秒内未启动。请把 drill-tool 窗口里的报错信息截图反馈。
  pause
  exit /b 1
)
echo 服务已启动，streamlit 应已自动打开浏览器。若没有，请手动访问 http://localhost:%PORT%
echo 本窗口可关闭；服务窗口（drill-tool）保持运行，关闭服务请关闭该窗口。
