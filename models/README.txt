本目录用于存放预训练权重，因体积较大（约 27GB）不随 Git 仓库分发。

需要下载到本目录的只有一项：

1) models/Wan2.1-T2V-1.3B-Diffusers/
   主模型（diffusers 格式，verify_model.py / train.py / infer.py 都读这里）。可用：
     python scripts/_download_model_modelscope.py
   或从 https://huggingface.co/Wan-AI/Wan2.1-T2V-1.3B-Diffusers 下载。

说明：深度模型（Depth-Anything-V2-Small）不需要手动放在这里——拓展部分的「真实视频后处理」
首次运行时会自动下载到 C:\Users\<用户名>\.cache\huggingface\hub（已走 hf-mirror 镜像）。

训练/推理前请确认本目录下的 Wan2.1-T2V-1.3B-Diffusers 存在且非空，否则程序会提示找不到模型。
