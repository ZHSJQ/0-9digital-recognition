# -*- coding: utf-8 -*-
"""
make_figs.py —— 生成报告里用到的几张图

    figs/mnist_samples.png   MNIST 长什么样（0~9 各一张）
    figs/train_curve.png     训练曲线：损失一路降、准确率一路升
    figs/prob_bar.png        单张图的 10 类概率分布（对应网页右侧那根柱子图）

依赖 mn.py 跑完后生成的 history.json。

用法：
    python make_figs.py
"""

import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torchvision
import torchvision.transforms as transforms

from model import DigitCNN

MNIST_MEAN, MNIST_STD = (0.1307,), (0.3081,)


def fig_samples():
    """0~9 各挑一张，展示原始数据的样子。"""
    ds = torchvision.datasets.MNIST(root="./data", train=True, download=True)
    fig, axes = plt.subplots(2, 5, figsize=(7.8, 3.4))
    shown = 0
    for i in range(len(ds)):
        img, label = ds.data[i], int(ds.targets[i])
        if label != shown:
            continue
        ax = axes.ravel()[shown]
        ax.imshow(img.numpy(), cmap="gray")
        ax.set_title(str(label), fontsize=11)
        ax.axis("off")
        shown += 1
        if shown == 10:
            break
    fig.tight_layout()
    fig.savefig("figs/mnist_samples.png", dpi=200)
    plt.close(fig)
    print("saved figs/mnist_samples.png")


def fig_train_curve():
    """把 history.json 画成两条曲线。"""
    with open("history.json", encoding="utf-8") as f:
        h = json.load(f)

    ep = h["epoch"]
    fig, ax1 = plt.subplots(figsize=(6.8, 3.8))
    ax1.plot(ep, h["train_loss"], "o-", color="#c53030", label="Training loss")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Training loss", color="#c53030")
    ax1.tick_params(axis="y", labelcolor="#c53030")
    ax1.set_xticks(ep)
    ax1.grid(alpha=0.25)

    ax2 = ax1.twinx()
    ax2.plot(ep, [a * 100 for a in h["train_acc"]], "s--", color="#2b6cb0", label="Train acc")
    ax2.plot(ep, [a * 100 for a in h["val_acc"]], "^-", color="#2f855a", label="Val acc")
    ax2.set_ylabel("Accuracy (%)")
    ax2.set_ylim(min(h["train_acc"]) * 100 - 1.5, 100.3)

    lines = ax1.get_lines() + ax2.get_lines()
    ax1.legend(lines, [l.get_label() for l in lines], loc="center right", fontsize=9)
    fig.tight_layout()
    fig.savefig("figs/train_curve.png", dpi=200)
    plt.close(fig)
    print("saved figs/train_curve.png")


def fig_prob_bar():
    """挑一张“模型不太确定但答对了”的测试图，展示 10 类概率——就是网页里那根柱状图。"""
    tf = transforms.Compose([transforms.ToTensor(), transforms.Normalize(MNIST_MEAN, MNIST_STD)])
    ds = torchvision.datasets.MNIST(root="./data", train=False, download=True, transform=tf)

    model = DigitCNN()
    model.load_state_dict(torch.load("mnist_cnn.pth", map_location="cpu"))
    model.eval()

    # 找一张预测正确、但把握度只有 85%~95% 的图，比挑一张 100% 的更说明问题
    chosen = None
    with torch.no_grad():
        for idx in range(500):
            img, label = ds[idx]
            probs = torch.softmax(model(img.unsqueeze(0)), dim=1).squeeze().numpy()
            pred = int(probs.argmax())
            if pred == int(label) and 0.85 <= probs[pred] <= 0.95:
                chosen = (idx, img, int(label), probs)
                break
    if chosen is None:
        idx = 3
        img, label = ds[idx]
        with torch.no_grad():
            probs = torch.softmax(model(img.unsqueeze(0)), dim=1).squeeze().numpy()
        chosen = (idx, img, int(label), probs)

    idx, img, label, probs = chosen
    fig, axes = plt.subplots(1, 2, figsize=(7.6, 3.0), gridspec_kw={"width_ratios": [1, 2.4]})
    axes[0].imshow(img.squeeze(), cmap="gray")
    axes[0].set_title(f"输入图（真值 {label}）", fontsize=9)
    axes[0].axis("off")

    colors = ["#2b6cb0" if i == probs.argmax() else "#cbd5e0" for i in range(10)]
    axes[1].bar(range(10), probs * 100, color=colors)
    axes[1].set_xticks(range(10))
    axes[1].set_xlabel("类别")
    axes[1].set_ylabel("概率（%）")
    axes[1].set_ylim(0, 105)
    axes[1].set_title(f"预测 {int(probs.argmax())}，把握度 {probs.max() * 100:.1f}%", fontsize=10)
    fig.tight_layout()
    fig.savefig("figs/prob_bar.png", dpi=200)
    plt.close(fig)
    print(f"saved figs/prob_bar.png (idx={idx}, true={label})")


if __name__ == "__main__":
    fig_samples()
    fig_train_curve()
    fig_prob_bar()