# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

ToonCrafter: 基于预训练图像到视频扩散模型的卡通帧插值系统。输入起始帧和结束帧，生成中间过渡动画。

## Environment Setup

```bash
# 创建并激活 conda 环境
conda create -n tooncrafter python=3.8.5
conda activate tooncrafter
pip install -r requirements.txt
```

**依赖关键点**:
- PyTorch 2.0.0 + torchvision
- pytorch_lightning 1.9.3
- xformers (用于高效 attention)
- gradio (Web UI)
- open_clip_torch (CLIP 编码器)

## Model Setup

```bash
# 下载预训练模型 (必须)
# 从 HuggingFace 下载: https://huggingface.co/Doubiiu/ToonCrafter/blob/main/model.ckpt
# 放置到: checkpoints/tooncrafter_512_interp_v1/model.ckpt
mkdir -p checkpoints/tooncrafter_512_interp_v1
# 手动下载后放入上述目录
```

## Running Inference

### 命令行推理
```bash
# 编辑 scripts/run.sh 配置参数后运行
sh scripts/run.sh

# 关键参数:
# - ckpt: checkpoints/tooncrafter_512_interp_v1/model.ckpt
# - config: configs/inference_512_v1.0.yaml
# - prompt_dir: prompts/512_interp/ (包含图像对和 txt 提示词)
# - frame_stride (FS): 5-30, 越小运动幅度越大
# - video_length: 16 帧
# - resolution: 320x512
```

### Gradio Web UI
```bash
python gradio_app.py
# 默认启动在 localhost:7860
# 可修改 launch() 参数指定 server_name 和 port
```

## Architecture

### 核心模块结构

```
lvdm/                          # Latent Video Diffusion Model 核心
├── models/
│   ├── ddpm3d.py             # 3D DDPM 主模型 (LatentVisualDiffusion)
│   ├── autoencoder.py        # VAE 编码器/解码器
│   ├── autoencoder_dualref.py # 双参考帧 VAE (用于插值)
│   └── samplers/
│       ├── ddim.py           # DDIM 采样器
│       └── ddim_multiplecond.py # 多条件 DDIM
├── modules/
│   ├── networks/
│   │   ├── openaimodel3d.py  # 3D UNet 主干网络
│   │   └── ae_modules.py     # VAE 模块
│   ├── encoders/
│   │   ├── condition.py      # CLIP 文本/图像编码器
│   │   └── resampler.py      # 图像特征重采样器
│   └── attention.py          # 时空注意力机制
├── data/                      # 数据加载器
└── distributions.py           # 高斯分布工具

scripts/
├── evaluation/
│   ├── inference.py          # 批量推理脚本
│   └── funcs.py              # 推理工具函数
└── gradio/
    ├── i2v_test_application.py # Gradio 后端逻辑
    └── i2v_test.py

configs/
└── inference_512_v1.0.yaml   # 模型配置 (OmegaConf)
```

### 模型架构要点

**LatentVisualDiffusion** (lvdm/models/ddpm3d.py):
- 基于 v-parameterization 的扩散模型
- Zero-SNR beta rescaling
- 混合条件: 文本 (crossattn) + 图像 (concat)
- 16 帧时序长度, 4 通道 latent

**UNet3D** (lvdm/modules/networks/openaimodel3d.py):
- 输入: 8 通道 (4 latent + 4 参考帧 latent concat)
- 输出: 4 通道
- 320 base channels, 4 层 (1x, 2x, 4x, 4x)
- Temporal conv + temporal attention
- Image cross-attention (用于参考帧引导)
- FPS 条件嵌入

**AutoencoderKL_Dualref** (lvdm/models/autoencoder.py):
- 双参考帧 VAE: 同时编码起始帧和结束帧
- 8x 空间下采样 (512x320 -> 64x40)
- 4 维 latent space
- Per-frame encoding (perframe_ae=True)

**Conditioning**:
- 文本: FrozenOpenCLIPEmbedder (penultimate layer)
- 图像: FrozenOpenCLIPImageEmbedderV2 (1280 dim)
- 图像特征通过 Resampler 投影到 1024 dim, 16 queries

### 推理流程

1. **加载模型**: `instantiate_from_config()` 从 yaml 构建模型
2. **编码输入**:
   - 起始/结束帧 -> VAE encoder -> latent (重复到 8 帧)
   - 文本提示 -> CLIP text encoder
   - 参考帧 -> CLIP image encoder -> Resampler
3. **DDIM 采样**: 50 步, CFG scale 7.5, eta 1.0
4. **解码**: latent -> VAE decoder -> 16 帧视频 (320x512)

## Key Configuration

**configs/inference_512_v1.0.yaml** 关键参数:
- `temporal_length: 16` - 生成帧数
- `image_size: [40, 64]` - latent 空间尺寸 (对应 320x512)
- `in_channels: 8` - UNet 输入 (4 noise + 4 ref concat)
- `perframe_ae: True` - 逐帧 VAE 编解码 (降低显存)
- `loop_video: true` - 循环视频生成
- `fps_condition_type: 'fps'` - FPS 条件控制

## GPU Memory

- **官方实现**: ~24-27GB (A100, 50 steps, perframe_ae=True)
- **社区优化**: ~10-12GB (fp16 pruned model, ComfyUI)
- **推理时间**: ~24s (A100, 50 steps)

## Development Notes

- **模型检查点**: 必须放在 `checkpoints/tooncrafter_512_interp_v1/model.ckpt`
- **提示词格式**: `prompts/` 目录需包含图像对 (frame1.png, frame3.png) 和对应 .txt 文件
- **图像命名**: 插值模式下, 图像按 `2*idx` 和 `2*idx+1` 索引读取
- **FPS 参数**: `frame_stride` 控制运动幅度, 推荐 5-30 (越小运动越大)
- **显存优化**: 使用 `perframe_ae=True` 和 `use_checkpoint=True` 降低显存

## Testing

无正式测试套件。验证方法:
```bash
# 使用示例数据测试推理
sh scripts/run.sh
# 检查 results/ 目录输出视频
```

## Common Issues

1. **OOM**: 降低 `ddim_steps`, 启用 `perframe_ae`, 或使用社区 fp16 模型
2. **模型未找到**: 确认 checkpoint 路径正确, 文件完整下载
3. **CUDA 版本**: 需要 CUDA 11.x+ 支持 xformers
