import os, argparse
import sys
import gradio as gr
from scripts.gradio.i2v_test_application import Image2Video
sys.path.insert(1, os.path.join(sys.path[0], 'lvdm'))


i2v_examples_interp_512 = [
    ['prompts/512_interp/74906_1462_frame1.png', 'walking man', 50, 7.5, 1.0, 10, 123, 'prompts/512_interp/74906_1462_frame3.png'],
    ['prompts/512_interp/Japan_v2_2_062266_s2_frame1.png', 'an anime scene', 50, 7.5, 1.0, 10, 789, 'prompts/512_interp/Japan_v2_2_062266_s2_frame3.png'],
    ['prompts/512_interp/Japan_v2_3_119235_s2_frame1.png', 'an anime scene', 50, 7.5, 1.0, 10, 123, 'prompts/512_interp/Japan_v2_3_119235_s2_frame3.png'],
]


# 自定义 CSS 样式
custom_css = """
    .gradio-container {
        width: 90vw !important;
        max-width: 90vw !important;
        margin-left: 5vw !important;
        margin-right: 5vw !important;
        padding-left: 0 !important;
        padding-right: 0 !important;
    }
    .gradio-container .block,
    .gradio-container .gr-group,
    .gradio-container .gr-form,
    .gradio-container .gr-panel {
        width: 100% !important;
        max-width: 100% !important;
    }
    .header-box {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 30px;
        text-align: center;
        border-radius: 10px;
        margin-bottom: 20px;
    }
    .header-title {
        color: white;
        font-size: 2.5em;
        font-weight: bold;
        text-shadow: 2px 2px 4px rgba(0,0,0,0.3);
        margin-bottom: 10px;
    }
    .header-subtitle {
        color: white;
        font-size: 1.1em;
        text-shadow: 1px 1px 2px rgba(0,0,0,0.3);
        margin: 5px 0;
    }
    #result-video {
        display: flex;
        justify-content: center;
    }
    #result-video video {
        display: block;
        width: auto !important;
        max-width: 800px !important;
        margin: 0 auto !important;
    }
"""


def dynamicrafter_demo(result_dir='./outputs/', res=512):
    if res == 1024:
        resolution = '576_1024'
    elif res == 512:
        resolution = '320_512'
    elif res == 256:
        resolution = '256_256'
    else:
        raise NotImplementedError(f"Unsupported resolution: {res}")

    image2video = Image2Video(result_dir, resolution=resolution)

    with gr.Blocks(theme=gr.themes.Soft(), css=custom_css) as dynamicrafter_iface:
        # 标题区域
        gr.HTML("""
            <div class="header-box">
                <div class="header-title">ToonCrafter 动画生成器</div>
                <div class="header-subtitle">webUI二次开发 by 科哥 | 微信：312088415 公众号：科哥玩AI</div>
                <div class="header-subtitle">承诺永远开源使用 但是需要保留本人版权信息！</div>
            </div>
        """)

        with gr.Column():
            # 输入区
            with gr.Group():
                gr.Markdown("### 📥 输入设置")
                input_image1 = gr.Image(label="起始帧图片", type="numpy")
                input_image2 = gr.Image(label="结束帧图片", type="numpy")
                prompt = gr.Textbox(
                    label="提示词",
                    placeholder="描述动画内容，例如：一个行走的人、动漫场景等",
                    lines=2
                )

            # 参数区
            with gr.Group():
                gr.Markdown("### ⚙️ 生成参数")
                with gr.Row():
                    steps = gr.Slider(1, 60, 50, step=1, label="采样步数 (Steps)")
                    cfg_scale = gr.Slider(1.0, 15.0, 7.5, step=0.5, label="CFG强度 (CFG Scale)")
                with gr.Row():
                    fps = gr.Slider(5, 30, 10, step=1, label="帧率 (FPS)")
                    seed = gr.Slider(0, 50000, 123, step=1, label="随机种子 (Seed)")
                eta = gr.Slider(0.0, 1.0, 1.0, step=0.1, label="ETA")

            generate_btn = gr.Button("🎬 生成动画", variant="primary", size="lg")

            # 输出区
            with gr.Group():
                gr.Markdown("### 🎥 生成结果")
                output_video = gr.Video(label="生成的视频", autoplay=True, elem_id="result-video")

            # 示例
            gr.Markdown("### 💡 示例")
            gr.Examples(
                examples=i2v_examples_interp_512,
                inputs=[input_image1, prompt, steps, cfg_scale, eta, fps, seed, input_image2],
                outputs=[output_video],
                fn=image2video.get_image,
                cache_examples=False,
            )

        # 绑定事件
        generate_btn.click(
            fn=image2video.get_image,
            inputs=[input_image1, prompt, steps, cfg_scale, eta, fps, seed, input_image2],
            outputs=[output_video]
        )

    return dynamicrafter_iface


def get_parser():
    parser = argparse.ArgumentParser()
    return parser


if __name__ == "__main__":
    parser = get_parser()
    args = parser.parse_args()

    result_dir = os.path.join('./', 'outputs')
    dynamicrafter_iface = dynamicrafter_demo(result_dir)
    dynamicrafter_iface.queue(max_size=12)
    dynamicrafter_iface.launch(server_name='0.0.0.0', server_port=7860, max_threads=1)
