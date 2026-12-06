#!/bin/bash
# 双击我就能启动手写数字识别
# 如果提示“权限不足”或“无法打开”，先在终端执行一次：chmod +x 启动.command

cd "$(dirname "$0")" || exit 1

echo "================================================"
echo "  手写数字识别 · 正在启动"
echo "================================================"
echo ""

# 1. 找一个能用的 Python：优先项目里的 .venv，其次系统 python3
if [ -x ".venv/bin/python" ]; then
    PY=".venv/bin/python"
    echo "使用虚拟环境：.venv"
elif command -v python3 >/dev/null 2>&1; then
    PY="python3"
    echo "使用系统 Python：$(command -v python3)"
else
    echo "❌ 没找到 Python。请先安装 Python 3.10 或更高版本。"
    echo "   下载地址：https://www.python.org/downloads/"
    echo ""
    read -n 1 -s -r -p "按任意键关闭窗口"
    exit 1
fi

# 2. 检查依赖是否齐全，缺了就自动装
if ! "$PY" -c "import streamlit, torch" >/dev/null 2>&1; then
    echo ""
    echo "⚠️  检测到依赖缺失，正在自动安装（第一次需要几分钟，请耐心等待）"
    echo ""
    "$PY" -m pip install -r requirements.txt -i https://pypi.tuna.tsinghua.edu.cn/simple
    if [ $? -ne 0 ]; then
        echo ""
        echo "❌ 安装失败。请把上面的报错信息截图发给同学或老师。"
        read -n 1 -s -r -p "按任意键关闭窗口"
        exit 1
    fi
fi

# 3. 启动网页应用
echo ""
echo "✅ 依赖已就绪，正在启动……"
echo "   浏览器会自动打开，如果没有请手动访问： http://localhost:8501"
echo ""
echo "   >>> 关闭这个窗口 = 停止程序 <<<"
echo ""

"$PY" -m streamlit run app.py --server.headless false

# 程序异常退出时别让窗口一闪而过
echo ""
read -n 1 -s -r -p "程序已退出，按任意键关闭窗口"