# -*- coding: utf-8 -*-
"""
preprocess_compare.py —— 画布输入到底会不会被认对？三套预处理对比

背景：模型在 MNIST 测试集上有 98% 以上的准确率，但真人用鼠标在 300×300 的画布上
写的数字，和 MNIST 里的图有两处明显差别：
    ① 数字只占画布中间一小块，周围全是白边
    ② 笔画是鼠标画出来的粗线条，不是 MNIST 那种细笔画

原版 app.py 只做了“整张图缩放 + 反色 + Normalize(0.5)”，实测识别效果明显打折。
本脚本用真实的 MNIST 图片模拟“画布输入”，分别测试三种处理方式：

    A 旧版：整图缩放到 28×28 + 按 0.5 归一化（原代码的做法）
    B 过渡：整图缩放到 28×28 + 按训练时的 0.1307/0.3081 归一化（只修归一化）
    C 新版：裁剪笔迹 → 等比缩放到 20×20 → 居中到 28×28 + 正确归一化

用法：
    python preprocess_compare.py
输出：
    控制台准确率 + figs/preprocess_steps.png + preprocess_result.json
"""

import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torchvision
import torchvision.transforms as transforms
from PIL import Image

from model import DigitCNN

MNIST_MEAN, MNIST_STD = (0.1307,), (0.3081,)
N_SAMPLE = 500  # 用 500 张做统计，够稳定又快


# ---------------------------------------------------------------- #
# 模拟画布：把 MNIST 的 28×28 放大成 300×300 的白底黑字大图
# ---------------------------------------------------------------- #
def simulate_canvas(img28, canvas=300, digit_size=200):
    """MNIST 是“黑底白字”，人的画布是“白底黑字”，放大后贴到白底中央。"""
    inv = 255 - np.asarray(img28, dtype=np.uint8)
    im = Image.fromarray(inv).resize((digit_size, digit_size), Image.BICUBIC)
    bg = Image.new("L", (canvas, canvas), 255)
    off = (canvas - digit_size) // 2
    bg.paste(im, (off, off))
    return bg.convert("RGB")


# ---------------------------------------------------------------- #
# 三种预处理
# ---------------------------------------------------------------- #
def prep_A_old(img_rgb):
    """A 旧版：转灰度 → 反色 → 整图缩放到 28×28 → Normalize(0.5, 0.5)"""
    gray = img_rgb.convert("L")
    arr = 255 - np.array(gray)
    im = Image.fromarray(arr).resize((28, 28))  # 默认 BICUBIC
    t = transforms.ToTensor()(im)
    return transforms.Normalize((0.5,), (0.5,))(t).unsqueeze(0)


def prep_B_scale_only(img_rgb):
    """B 过渡：同样整图缩放，但归一化改成和训练一致"""
    gray = img_rgb.convert("L")
    arr = 255 - np.array(gray)
    im = Image.fromarray(arr).resize((28, 28))
    t = transforms.ToTensor()(im)
    return transforms.Normalize(MNIST_MEAN, MNIST_STD)(t).unsqueeze(0)


def prep_C_new(img_rgb):
    """C 新版：先按笔迹裁剪，再等比缩放居中（与 app.py 中 canvas_to_28 完全一致）"""
    gray = img_rgb.convert("L")
    arr = 255 - np.array(gray)

    ys, xs = np.nonzero(arr > 50)
    if len(xs) == 0:
        return None
    x0, x1, y0, y1 = xs.min(), xs.max(), ys.min(), ys.max()
    crop = arr[y0:y1 + 1, x0:x1 + 1]

    h, w = crop.shape
    scale = 20.0 / max(w, h)
    new_w, new_h = max(1, int(round(w * scale))), max(1, int(round(h * scale)))
    crop_img = Image.fromarray(crop).resize((new_w, new_h), Image.LANCZOS)

    canvas28 = Image.new("L", (28, 28), 0)
    canvas28.paste(crop_img, ((28 - new_w) // 2, (28 - new_h) // 2))

    t = transforms.ToTensor()(canvas28)
    return transforms.Normalize(MNIST_MEAN, MNIST_STD)(t).unsqueeze(0)


def main():
    device = torch.device("cpu")
    model = DigitCNN()
    model.load_state_dict(torch.load("mnist_cnn.pth", map_location=device))
    model.eval()

    ds = torchvision.datasets.MNIST(root="./data", train=False, download=False)
    rng = np.random.default_rng(7)
    idx = rng.choice(len(ds), N_SAMPLE, replace=False)

    methods = [("A 旧版：整图缩放 + 0.5 归一化", prep_A_old),
               ("B 只修归一化", prep_B_scale_only),
               ("C 新版：裁剪 + 居中 + 正确归一化", prep_C_new)]

    results, keep_example = [], None
    for name, fn in methods:
        correct = 0
        for i in idx:
            img28, label = ds.data[i].numpy(), int(ds.targets[i])
            canvas = simulate_canvas(img28)
            x = fn(canvas)
            if x is None:
                continue
            with torch.no_grad():
                pred = model(x).argmax(1).item()
            correct += (pred == label)
            if keep_example is None and name.startswith("A"):
                keep_example = (img28, canvas, fn)
        acc = correct / len(idx)
        results.append({"name": name, "accuracy": round(float(acc), 4)})
        print(f"{name:<34} 准确率 {acc:.2%}")

    # ---------- 画一张图说明“为什么必须裁剪居中” ----------
    img28, label = ds.data[idx[0]].numpy(), int(ds.targets[idx[0]])
    canvas = simulate_canvas(img28)
    gray = canvas.convert("L")
    arr = 255 - np.array(gray)
    old28 = Image.fromarray(arr).resize((28, 28))

    ys, xs = np.nonzero(arr > 50)
    crop = arr[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    h, w = crop.shape
    scale = 20.0 / max(w, h)
    nw, nh = max(1, int(round(w * scale))), max(1, int(round(h * scale)))
    crop_img = Image.fromarray(crop).resize((nw, nh), Image.LANCZOS)
    new28 = Image.new("L", (28, 28), 0)
    new28.paste(crop_img, ((28 - nw) // 2, (28 - nh) // 2))

    fig, axes = plt.subplots(1, 4, figsize=(8.2, 3.1))
    panels = [(canvas.convert("L"), "① 画布原图\n300×300"),
              (Image.fromarray(arr), "② 反色\n黑底白字"),
              (old28, "③ 旧版整图缩放\n笔画又细又淡"),
              (new28, "④ 新版裁剪居中\n笔画饱满")]
    for ax, (im, title) in zip(axes, panels):
        ax.imshow(im, cmap="gray")
        ax.set_title(title, fontsize=11)
        ax.axis("off")
    fig.tight_layout()
    fig.subplots_adjust(top=0.80)
    fig.suptitle(f"同一张图（真实标签 {label}）的四种形态", fontsize=12, y=0.97)
    fig.savefig("figs/preprocess_steps.png", dpi=200)
    plt.close(fig)

    with open("preprocess_result.json", "w", encoding="utf-8") as f:
        json.dump({"n_sample": N_SAMPLE, "results": results}, f, ensure_ascii=False, indent=2)
    print("\n结果已写入 preprocess_result.json，示意图存到 figs/preprocess_steps.png")


if __name__ == "__main__":
    main()