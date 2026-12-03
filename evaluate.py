# -*- coding: utf-8 -*-
"""
evaluate.py —— 训练好的模型到底行不行？在这里做完整评估

三项内容：
    1. 测试集整体准确率
    2. 混淆矩阵：哪些数字之间最容易认错（并画成热图存到 figs/）
    3. 错分样本：把认错的图挑出来排成一张图，人工看看错在哪

用法：
    python evaluate.py
输出：
    控制台报告 + figs/confusion_matrix.png + figs/misclassified.png + eval_result.json
"""

import json

import matplotlib
matplotlib.use("Agg")  # 无界面环境下画图必须用 Agg 后端，否则会报错
import matplotlib.pyplot as plt
import numpy as np
import torch
import torchvision
import torchvision.transforms as transforms
from torch.utils.data import DataLoader

from model import DigitCNN

# 中文字体：Linux 下找得到就用，找不到退回默认字体（图里的中文会变成方块，但不影响数字）
plt.rcParams["axes.unicode_minus"] = False
try:
    import matplotlib.font_manager as fm
    candidates = [f.fname for f in fm.fontManager.ttflist
                  if any(k in f.name for k in ("Noto Sans CJK", "WenQuanYi", "SimHei", "Source Han"))]
    if candidates:
        fm.fontManager.addfont(candidates[0])
        plt.rcParams["font.family"] = fm.FontProperties(fname=candidates[0]).get_name()
except Exception:
    pass

MNIST_MEAN, MNIST_STD = (0.1307,), (0.3081,)
transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize(MNIST_MEAN, MNIST_STD),
])


def main():
    device = torch.device("cpu")
    test_set = torchvision.datasets.MNIST(root="./data", train=False, download=True, transform=transform)
    test_loader = DataLoader(test_set, batch_size=512, shuffle=False)

    model = DigitCNN()
    model.load_state_dict(torch.load("mnist_cnn.pth", map_location=device))
    model.eval()

    # ---------- 1. 逐张预测，收集结果 ----------
    all_preds, all_labels, all_probs = [], [], []
    with torch.no_grad():
        for images, labels in test_loader:
            logits = model(images)
            probs = torch.softmax(logits, dim=1)
            all_preds.append(probs.argmax(1))
            all_probs.append(probs)
            all_labels.append(labels)

    preds = torch.cat(all_preds).numpy()
    labels = torch.cat(all_labels).numpy()
    probs = torch.cat(all_probs).numpy()

    acc = (preds == labels).mean()
    print(f"测试集样本数：{len(labels)}")
    print(f"整体准确率：{acc:.4%}（错 {int((preds != labels).sum())} 张）")

    # ---------- 2. 混淆矩阵 ----------
    # cm[i][j] = 真实是 i、被预测成 j 的张数；对角线是认对的
    cm = np.zeros((10, 10), dtype=int)
    for t, p in zip(labels, preds):
        cm[t][p] += 1

    print("\n每个数字的准确率：")
    per_class = {}
    for d in range(10):
        a = cm[d][d] / cm[d].sum()
        per_class[d] = round(float(a), 4)
        print(f"  数字 {d}：{a:.2%}（共 {cm[d].sum()} 张）")

    # 找出除对角线外最大的几个格子，就是最容易混的两组
    off = cm.copy()
    np.fill_diagonal(off, 0)
    pairs = []
    for _ in range(3):
        idx = np.unravel_index(np.argmax(off), off.shape)
        pairs.append({"true": int(idx[0]), "pred": int(idx[1]), "count": int(off[idx])})
        off[idx] = 0
    print("\n最容易认错的三组（真实 → 预测）：")
    for p in pairs:
        print(f"  {p['true']} → {p['pred']}：{p['count']} 张")

    # 画热图
    fig, ax = plt.subplots(figsize=(6.2, 5.4))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xlabel("预测类别")
    ax.set_ylabel("真实类别")
    ax.set_xticks(range(10))
    ax.set_yticks(range(10))
    for i in range(10):
        for j in range(10):
            v = cm[i][j]
            if v:
                ax.text(j, i, str(v), ha="center", va="center",
                        fontsize=7.5, color="white" if v > cm.max() * 0.5 else "#333333")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
    fig.tight_layout()
    fig.savefig("figs/confusion_matrix.png", dpi=200)
    plt.close(fig)

    # ---------- 3. 错分样本 ----------
    wrong_idx = np.where(preds != labels)[0]
    # 挑“模型最自信却答错”的 24 张：这类错误最能说明问题
    wrong_conf = probs[wrong_idx, preds[wrong_idx]]
    pick = wrong_idx[np.argsort(-wrong_conf)][:24]

    fig, axes = plt.subplots(4, 6, figsize=(9, 6.4))
    for ax, i in zip(axes.ravel(), pick):
        img = test_set.data[i].numpy()
        ax.imshow(img, cmap="gray")
        ax.set_title(f"真值 {labels[i]} → 预测 {preds[i]}\n置信度 {probs[i, preds[i]] * 100:.0f}%",
                     fontsize=8)
        ax.axis("off")
    for ax in axes.ravel()[len(pick):]:
        ax.axis("off")
    fig.suptitle("模型最自信却答错的 24 张图", fontsize=11)
    fig.tight_layout()
    fig.savefig("figs/misclassified.png", dpi=200)
    plt.close(fig)

    result = {
        "test_size": int(len(labels)),
        "accuracy": round(float(acc), 4),
        "wrong_count": int((preds != labels).sum()),
        "per_class_acc": per_class,
        "top_confusions": pairs,
        "confusion_matrix": cm.tolist(),
    }
    with open("eval_result.json", "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
    print("\n结果已写入 eval_result.json，图存到 figs/")


if __name__ == "__main__":
    main()