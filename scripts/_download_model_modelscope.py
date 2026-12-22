"""从魔搭 ModelScope（阿里云国内 CDN）下载 Wan2.1-T2V-1.3B diffusers 模型。

比 hf-mirror 快很多（国内 CDN，通常 10–50 MB/s）。会复用已下载的文件，只补缺的。
"""
import os
from pathlib import Path

# 国内镜像已内置（modelscope.cn 本身就在国内，无需代理）
from modelscope import snapshot_download

ROOT = Path(__file__).resolve().parent.parent
MODEL_ID = "Wan-AI/Wan2.1-T2V-1.3B-Diffusers"
LOCAL = os.environ.get("LISM_MODEL_DIR", str(ROOT / "models" / "Wan2.1-T2V-1.3B-Diffusers"))

print(f"Downloading (ModelScope) {MODEL_ID} -> {LOCAL}", flush=True)
path = snapshot_download(
    MODEL_ID,
    local_dir=LOCAL,
    max_workers=8,  # 并行下载多个文件，提速
    # 跳过示例图片/视频和说明文档，只下模型必需文件
    ignore_file_pattern=[
        "assets/*",
        "examples/*",
        "*.md",
        ".gitattributes",
        "configuration.json",
    ],
)
print(f"DONE -> {path}", flush=True)
