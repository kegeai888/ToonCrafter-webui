#!/bin/bash

echo "=== ToonCrafter WebUI 启动脚本 ==="
echo ""

# 检查端口占用
echo "检查端口 7860 占用情况..."
PID=$(lsof -ti:7860 2>/dev/null)

if [ ! -z "$PID" ]; then
    echo "发现进程 $PID 占用端口 7860，正在终止..."
    kill -9 $PID
    if [ $? -eq 0 ]; then
        echo "✓ 进程已终止"
    else
        echo "✗ 终止进程失败，请手动检查"
        exit 1
    fi
else
    echo "✓ 端口 7860 未被占用"
fi

echo ""
echo "等待 2 秒确保端口释放..."
sleep 2

echo ""
echo "设置 HuggingFace 加速..."
export HF_ENDPOINT=http://hf.x-gpu.com

echo "激活 base 环境..."
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate base

echo ""
echo "启动 ToonCrafter WebUI..."
cd /root/ToonCrafter
python gradio_app.py

# 如果需要后台运行，使用：
# nohup python gradio_app.py > logs/app.log 2>&1 &
# echo "WebUI 已在后台启动，日志文件: logs/app.log"
