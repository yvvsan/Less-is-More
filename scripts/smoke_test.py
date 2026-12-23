"""快速冒烟测试：不依赖下载的模型权重，验证 (1) conditioning 组件、(2) 合成渲染器。"""
import sys
from pathlib import Path

import cv2
import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))


def sharpness(frames_uint8):
    """Laplacian 方差作为清晰度度量：清晰帧 > 模糊帧。"""
    gray = cv2.cvtColor(frames_uint8[0], cv2.COLOR_BGR2GRAY)
    return cv2.Laplacian(gray, cv2.CV_64F).var()


def test_conditioning():
    import conditioning

    mlp = conditioning.ConditionMLP(embed_dim=256, num_tokens=4)
    c = torch.tensor([-1.0, 0.0, 1.0])
    out = mlp(c)
    assert out.shape == (3, 4, 256), out.shape

    attn = conditioning.ConditionCrossAttn(dim=1536, heads=12, head_dim=128, cond_dim=256, num_tokens=4)
    x = torch.randn(2, 100, 1536)
    cond = torch.randn(2, 4, 256)
    y = attn(x, cond)
    assert y.shape == x.shape, y.shape
    # zero-init to_out => 初始输出应接近 0
    assert y.abs().mean().item() < 1e-3, y.abs().mean().item()
    print("[OK] conditioning.ConditionMLP / ConditionCrossAttn 形状与零初始化正确", flush=True)


def test_renderers():
    import make_data

    rng = __import__("random").Random(0)
    # shutter: c=-1 清晰，c=+1 慢快门拖影
    sharp, _ = make_data.gen_shutter_sample(-1.0, 25, 256, 256, rng)
    blur, _ = make_data.gen_shutter_sample(1.0, 25, 256, 256, rng)
    assert sharp.shape == blur.shape == (25, 256, 256, 3)
    s_sharp, s_blur = sharpness(sharp), sharpness(blur)
    print(f"  shutter 清晰度: c=-1 -> {s_sharp:.1f}, c=+1 -> {s_blur:.1f}", flush=True)
    assert s_sharp > s_blur, "慢快门应比高速快门更模糊"

    # aperture: c=-1 小光圈清晰，c=+1 大光圈散景
    deep, _ = make_data.gen_aperture_sample(-1.0, 25, 256, 256, rng)
    shallow, _ = make_data.gen_aperture_sample(1.0, 25, 256, 256, rng)
    assert deep.shape == shallow.shape == (25, 256, 256, 3)
    s_deep, s_shallow = sharpness(deep), sharpness(shallow)
    print(f"  aperture 清晰度: c=-1 -> {s_deep:.1f}, c=+1 -> {s_shallow:.1f}", flush=True)
    assert s_deep > s_shallow, "大光圈应比小光圈更模糊"

    # 保存对比图便于目测
    out_img = ROOT / "smoke_render.png"
    grid = np.concatenate([sharp[12], blur[12], deep[12], shallow[12]], axis=1)
    cv2.imwrite(str(out_img), cv2.cvtColor(grid, cv2.COLOR_RGB2BGR))
    print("[OK] make_data 渲染器正确（清晰度梯度方向符合预期）", flush=True)
    print(f"  对比图: {out_img.name} (左→右: shutter清晰/快门模糊/aperture清晰/aperture散景)", flush=True)


if __name__ == "__main__":
    test_conditioning()
    test_renderers()
    print("\n全部冒烟测试通过。", flush=True)
