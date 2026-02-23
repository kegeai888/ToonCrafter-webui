# ToonCrafter 二次开发/优化/修复记录（维护回溯）

> 更新时间：2026-02-23
> 目的：沉淀本项目二次开发与排障经验，便于后续维护、问题定位、版本回滚。

---

## 1. 本轮工作目标

1. 解决推理阶段 CUDA OOM（重点在 VAE decoder cross-attention）。
2. 提升 WebUI 可用性与展示体验。
3. 增加可验证的测试入口与参数化控制。
4. 沉淀可复用的运维/排障经验。

---

## 2. 已完成改动总览

### A. 推理显存优化与稳定性修复

#### A1. 增加可控解码分块（核心）
- 文件：`scripts/test_inference.py`
- 改动：新增参数 `--decode-chunk-size`（默认 2）。
- 作用：控制 `model.en_and_decode_n_samples_a_time`，降低一次 decode 的峰值显存。

#### A2. WebUI 默认启用分块解码
- 文件：`scripts/gradio/i2v_test_application.py`
- 改动：模型加载后设置 `en_and_decode_n_samples_a_time`，当前默认值为 **2**。
- 备注：
  - `chunk=1`：更省显存，速度更慢。
  - `chunk=2`：当前默认，速度/显存平衡。

#### A3. 低显存降级路径（仅 chunk=1 时）
- 文件：`scripts/evaluation/funcs.py`
- 改动：在 `low_vram_mode=True` 时，跳过中间帧二次 decode 回填逻辑。
- 作用：进一步降低峰值显存（以可生成为优先，质量/细节有潜在影响）。

---

### B. OOM 根因定位与关键结论

#### B1. 根因
- 主要爆点在 decoder 的 ref cross-attention（fallback 路径）而非 DDIM 采样步数本身。
- xformers 初始状态与当前 torch/python/cuda 组合不匹配，导致 **xformers 扩展未加载**，退化到高显存 attention 路径。

#### B2. 最终有效修复
- 环境现状：
  - Python `3.12.11`
  - Torch `2.7.1+cu118`
  - Torchvision `0.22.1+cu118`
- 修复动作：
  - 卸载：`xformers 0.0.35`（不兼容）
  - 安装：`xformers 0.0.31.post1`（与当前 torch 匹配）
- 结果：
  - `xformers.ops.memory_efficient_attention` 可用。
  - 推理测试通过（`scripts/test_inference.py --steps 6`）。

#### B3. 经验
1. 先看报错栈位置，再判断是采样 OOM 还是解码/attention OOM。
2. `decode_chunk_size` 只能降峰值，不能替代 attention 内核兼容修复。
3. 对 ToonCrafter 这类负载，xformers 是否真正生效是成败关键。

---

### C. WebUI 展示优化

#### C1. 结果视频预览宽度与居中（按需求实现）
- 文件：`gradio_app.py`
- 改动：输出视频组件添加 `elem_id="result-video"`，并在 CSS 中配置：
  - 视频宽度大于 800px：仅显示 800px。
  - 视频宽度小于 800px：按实际宽度显示。
  - 输出区居中显示。

---

### D. 可观测性与测试验证

#### D1. 测试脚本增强
- 文件：`scripts/test_inference.py`
- 当前关键参数：
  - `--temporal-length`（默认 4）
  - `--decode-chunk-size`（默认 2）
- 作用：便于快速回归显存相关改动。

#### D2. 成功回归记录
- 成功命令示例：
  - `python scripts/test_inference.py --steps 6`
- 结果：`[PASS] Inference test passed.`，视频输出到 `outputs/`。

---

## 3. 关键文件变更清单（本轮重点）

1. `gradio_app.py`
   - 输出视频组件样式与居中。
2. `scripts/gradio/i2v_test_application.py`
   - 默认 decode chunk 调整为 2。
   - 根据 chunk 值设置 `low_vram_mode`。
3. `scripts/test_inference.py`
   - 新增 `--decode-chunk-size`。
   - 启动后将 chunk 参数注入模型。
4. `scripts/evaluation/funcs.py`
   - 低显存模式下跳过中间帧二次 decode。
5. `lvdm/models/autoencoder_dualref.py`
   - 已有 xformers fallback 与注意力路径相关改动（需与环境兼容性一起看）。

---

## 4. 当前默认行为（便于维护者快速理解）

- WebUI 默认：`decode_chunk_size = 2`。
- 仅当 chunk=1 时：`low_vram_mode=True`（触发更激进降显存策略）。
- 输出视频文件命名包含时间戳，避免覆盖。
- 生成结果视频预览：最大宽度 800，居中显示。

---

## 5. 常见问题与处理建议

### Q1：又出现 OOM，优先怎么排查？
1. 先确认 xformers 是否可用：
   - `python -c "import xformers, xformers.ops as xo; print(xformers.__version__, hasattr(xo,'memory_efficient_attention'))"`
2. 再降 `decode-chunk-size` 到 1 复测。
3. 必要时再降低 `temporal-length` 做极限回归。

### Q2：WebUI 启动被 kill（退出码 137）怎么办？
- 通常是系统/显存压力触发。
- 先清理占用进程，再单实例启动；确认没有并发推理任务。

### Q3：质量与显存如何权衡？
- 优先级：先可跑通，再逐步恢复质量。
- chunk=1 更稳，chunk=2 性能更平衡。

---

## 6. 后续维护建议

1. 固化环境版本矩阵（torch/torchvision/xformers/python），避免“可运行配置”漂移。
2. 将低显存模式做成显式开关（UI 或启动参数），便于运维切换。
3. 增加一次“启动后健康检查”（模型加载 + 1 次最小推理）。
4. 若后续升级 torch，请先验证 xformers 对应 wheel 可用性再切版本。

---

## 7. 版本回溯提示

若后续改动导致不稳定，建议按以下顺序回滚定位：
1. 先回滚环境（xformers 与 torch 匹配关系）。
2. 再回滚推理低显存逻辑（`funcs.py` 的二次 decode 跳过逻辑）。
3. 最后回滚 UI/CSS（与推理正确性无关，风险最低）。

---

## 8. 一句话总结

本轮最关键收益：**通过修复 xformers 与 torch 版本匹配，配合 decode 分块策略，把 OOM 从“经常失败”提升到“默认配置可稳定推理通过”。**

---

## 9. 仓库地址

- WebUI 代码仓库：**https://github.com/kegeai888/ToonCrafter-webui**
