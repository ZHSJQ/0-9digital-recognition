# 手写数字识别（Handwritten Digit Recognition）

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.x-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.30%2B-FF4B4B?logo=streamlit&logoColor=white)](https://streamlit.io/)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Version](https://img.shields.io/badge/version-v1.0.1-blue)](CHANGELOG.md)

> 基于 PyTorch 卷积神经网络 + Streamlit 交互画布的手写数字识别系统。
> MNIST 测试集 **98.98%**，模拟真人画布输入 **92.60%**，含经典算法对比与预处理消融实验。
> 《人工智能导论》选题四：经典机器学习算法实践（进阶档）课程实践项目，由 5 人小组共同维护。

## 目录

- [效果预览](#效果预览)
- [功能特性](#功能特性)
- [环境要求](#环境要求)
- [快速开始](#快速开始)
- [项目结构](#项目结构)
- [实验与脚本](#实验与脚本)
- [预处理为什么这么麻烦](#预处理为什么这么麻烦)
- [常见问题](#常见问题)
- [已知局限](#已知局限)
- [贡献者](#贡献者)
- [版本历史](#版本历史)
- [许可](#许可)

## 效果预览

| 评测项 | 数据 | 准确率 |
| --- | --- | --- |
| MNIST 测试集 | 10000 张（未参与训练） | **98.98%**（错 102 张） |
| 模拟真人画布输入 | 500 张（经 300×300 画布链路） | **92.60%** |
| 经典算法对比（同 10000 张训练） | 2000 张测试 | CNN 97.85% · SVM 96.50% · 随机森林 95.15% · KNN 93.95% · 逻辑回归 90.70% |

<p align="center">
  <img src="figs/train_curve.png" width="47%" alt="训练曲线">
  <img src="figs/confusion_matrix.png" width="41%" alt="混淆矩阵">
</p>
<p align="center">
  <img src="figs/preprocess_steps.png" width="47%" alt="预处理各阶段">
  <img src="figs/compare_models.png" width="45%" alt="经典算法对比">
</p>
<p align="center">
  <img src="figs/misclassified.png" width="47%" alt="最自信的错例">
  <img src="figs/prob_bar.png" width="40%" alt="单图概率分布">
</p>

- 训练 5 轮，CPU 总耗时约 70 秒；模型参数量 206,922（2 层卷积 + 2 层全连接的小 CNN）。
- 测试集最差的类别是 9（97.82%），最好的是 0（99.90%）；最易混淆的三组为 9→7（7 张）、6→0（6 张）、3→5（5 张）。

## 功能特性

- **交互式识别**：在 300×300 画布上用鼠标写 0~9，实时给出预测数字、置信度与 10 类概率分布柱状图
- **五步预处理**：转灰度 → 反色 → 裁剪笔迹外接框 → 等比缩放到 20×20 → 居中贴到 28×28，与 MNIST 构图对齐
- **犹豫提示**：第一名与第二名概率差小于 30% 时提示「模型在犹豫」，不做“硬猜”
- **可解释展示**：可展开查看预处理每一步的中间图，答辩演示友好
- **完整实验脚本**：测试集评估（混淆矩阵、错例）、四种经典算法对比、三套预处理消融、报告配图生成
- **可复现**：固定随机种子 42 划分验证集，逐轮记录损失与准确率，自动保存验证集最优权重

## 环境要求

| 项目 | 版本 / 说明 |
| --- | --- |
| 操作系统 | Windows 10/11、macOS 12+、Linux（开发与测试环境为 macOS Apple Silicon） |
| Python | ≥ 3.10（开发环境 3.12） |
| 深度学习框架 | PyTorch ≥ 2.0 + torchvision ≥ 0.15（CPU 即可） |
| Web 界面 | Streamlit ≥ 1.30 + streamlit-drawable-canvas ≥ 0.9 |
| 数据处理与绘图 | numpy ≥ 1.24、pillow ≥ 9.0、matplotlib ≥ 3.7 |
| 经典算法对比 | scikit-learn ≥ 1.3 |

```bash
pip install -r requirements.txt
```

如果只想训练和评估、不用网页，可以只装 CPU 版 PyTorch（体积小很多）：

```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
```

> 默认从 PyPI 安装的 PyTorch 可能带上 CUDA 依赖（2GB 以上）；本项目在 CPU 上训练一轮仅约 14 秒，CPU 版足够。

## 快速开始

**1. 训练模型**（首次运行会自动下载 MNIST 到 `./data`，约 11MB）

```bash
python mn.py                    # 默认 5 轮
python mn.py --epochs 8 --lr 0.0005
```

训练结束后生成 `mnist_cnn.pth`（验证集最优轮次，第 5 轮验证准确率 98.90%）与 `history.json`。

**2. 启动网页应用**

```bash
streamlit run app.py
```

浏览器打开 http://localhost:8501，在画布上写 0~9，点 **Predict**。
也可以不用命令行，直接双击一键启动脚本（自动找虚拟环境、缺依赖自动安装、启动应用）：

| 系统 | 双击这个文件 | 说明 |
| --- | --- | --- |
| macOS | `启动.command` | 首次若提示无法打开，在终端执行一次 `chmod +x 启动.command` |
| Windows | `启动.bat` | 需要已安装 Python 3.10+（安装时勾选 Add python.exe to PATH） |

Windows 下等价的手动命令为：

```bat
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

两个脚本都会优先使用项目里的 `.venv`，找不到时再用系统 Python，缺依赖时自动通过清华镜像安装。

**3. 评估与对比实验**

```bash
python evaluate.py            # 测试集准确率 + 混淆矩阵 + 错例图
python compare_classic.py     # 与经典算法对比（CPU 上约 2~3 分钟）
python preprocess_compare.py  # 预处理对比实验
python make_figs.py           # 生成报告配图（需先有 history.json）
```

## 项目结构

```text
handwritten-digit-recognition/
├── model.py                 # CNN 结构定义（训练与推理共用）
├── mn.py                    # 训练脚本：下载 MNIST、训练、评估、保存最优权重
├── app.py                   # Streamlit 网页应用：画布、预处理、预测展示
├── evaluate.py              # 测试集评估：准确率、混淆矩阵、错例可视化
├── compare_classic.py       # KNN / 逻辑回归 / 随机森林 / SVM 与 CNN 对比
├── preprocess_compare.py    # 三套画布预处理对照实验
├── make_figs.py             # 报告配图：样本图、训练曲线、概率分布图
├── mnist_cnn.pth            # 训练好的模型权重
├── history.json             # 每轮训练损失与准确率
├── eval_result.json         # 测试集评估结果（含混淆矩阵）
├── classic_result.json      # 五种算法对比结果
├── preprocess_result.json   # 三套预处理对比结果
├── figs/                    # README 与报告中使用的全部图片
├── 启动.command             # macOS 一键启动脚本
├── 启动.bat                 # Windows 一键启动脚本
├── requirements.txt         # 依赖清单
├── CHANGELOG.md             # 更新日志
└── LICENSE                  # MIT 许可
```

| 文件 | 作用 |
| --- | --- |
| `model.py` | CNN 结构定义，训练脚本和网页应用共用。`python model.py` 可打印结构与参数量 |
| `mn.py` | 训练脚本：下载 MNIST、训练、每轮评估、保存验证集最优权重 |
| `app.py` | 网页应用：画布书写、预处理、预测与概率展示 |
| `evaluate.py` | 测试集评估、混淆矩阵、错例可视化 |
| `compare_classic.py` | KNN / 逻辑回归 / 随机森林 / SVM 与 CNN 的横向对比 |
| `preprocess_compare.py` | 三套预处理的识别率对比实验（报告第四章的核心实验） |
| `make_figs.py` | 生成报告中的样本图、训练曲线、概率分布图 |
| `mnist_cnn.pth` | 训练好的模型权重 |
| `history.json` | 每轮的损失与准确率 |
| `eval_result.json` | 测试集评估结果（准确率、每类准确率、混淆矩阵） |
| `classic_result.json` | 五种算法的对比结果 |
| `preprocess_result.json` | 三套预处理的对比结果 |
| `figs/` | 报告中使用的全部图片 |
| `启动.command` | macOS 一键启动脚本（自动检查依赖并打开网页应用） |
| `启动.bat` | Windows 一键启动脚本（功能同上，自动使用 `.venv\Scripts\python.exe`） |

## 实验与脚本

### 测试集评估（`evaluate.py`）

- 整体准确率 **98.98%**（10000 张，错 102 张）
- 输出各类别准确率、10×10 混淆矩阵热图（`figs/confusion_matrix.png`）与「模型最自信却答错」的 24 张错例（`figs/misclassified.png`）
- 结果写入 `eval_result.json`

### 经典算法对比（`compare_classic.py`）

五个模型使用同一批数据：10000 张训练、2000 张测试。

| 算法 | 测试准确率 | 训练耗时 | 预测耗时 |
| --- | --- | --- | --- |
| KNN (k=3) | 93.95% | 0.00 s | 0.54 s |
| 逻辑回归 | 90.70% | 6.94 s | 0.04 s |
| 随机森林 (100 棵) | 95.15% | 3.61 s | 0.05 s |
| SVM (RBF 核) | 96.50% | 4.99 s | 2.32 s |
| CNN（本项目） | 97.85% | 50.45 s | 0.47 s |

CNN 比最强的经典算法 SVM 高 1.35 个百分点，但训练时间约十倍。小数据量、低算力场景下 SVM 的性价比很高；CNN 的优势在于可扩展性（数据增强、加深网络后还能继续提升）。

### 预处理消融（`preprocess_compare.py`）

| 方案 | 画布输入准确率 |
| --- | --- |
| A 旧版：整图缩放 + 0.5 归一化 | 82.60% |
| B 只修归一化 | 87.80% |
| C 新版：裁剪 + 居中 + 正确归一化 | 92.60% |

累计提升近 10 个百分点，问题不在模型，而在喂进去的图。

## 预处理为什么这么麻烦

原版只做了「整图缩放到 28×28 + 反色」，实测只有 82.60%。问题有两个：

1. **归一化参数和训练时不一致**（训练用 ToTensor，推理用 Normalize(0.5)）→ 修好后 87.80%
2. **整图缩放让笔画过细**（300×300 里数字只占中间一块）→ 改成「裁剪笔迹 → 等比缩放到 20×20 → 居中到 28×28」后 92.60%

`app.py` 里的 `canvas_to_28()` 就是最终版本，`preprocess_compare.py` 里保留了三套方案的对照实现。

## 常见问题

**Q：为什么测试集有 98.98%，画布上写却只有 92.60%？**
测试集图片干净、居中、笔画细而清晰；真人鼠标写的字更粗、更歪，且要先经过 300×300 → 28×28 的预处理。92.60% 还是用 MNIST 图放大模拟画布得到的偏乐观估计，真人输入会更低。

**Q：`app.py` 加载权重报 `size mismatch`？**
说明训练脚本和网页应用的模型结构不一致。本项目已把 `DigitCNN` 抽到 `model.py` 共用，改结构只需改这一处；改动后需要重新训练生成新的 `mnist_cnn.pth`。

**Q：在画布上画了非数字图形也给答案？**
模型是 10 类分类器，不做拒识；界面会在前二名差距小于 30% 时提示「模型在犹豫」，但不会拒绝输出。

**Q：每次训练结果都一样吗？**
验证集划分用固定种子 42，划分结果可复现；但训练本身未固定全局随机种子，权重会有小幅波动。

**Q：不想装几个 G 的 PyTorch？**
用 CPU 索引安装：`pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu`。

## 已知局限

- 只支持单个数字，不支持一张图里多个字符（需先做字符分割）
- 不做拒识：画任何图形都会给出 0~9 的答案（界面会用「前二名差距」提示模型在犹豫）
- 对连笔、超小字、写到边角的输入效果明显下降（训练数据没有覆盖这类情况）
- 后续方向：数据增强（随机旋转 ±10°、平移、粗细变化）→ 真人手写数据微调 → 加深网络

## 贡献者

本项目由 5 人小组按「数据 → 模型 → 训练 → 评估 → 应用」的数据流分工协作完成：

| 署名 | 负责环节 | 主要贡献 |
| --- | --- | --- |
| **ZHSJQ** | 训练调优与统稿 | `mn.py` 训练循环与超参数试验、验证集评估与最优权重保存、`启动.command` / `启动.bat`、文档统稿 |
| **DataPrep-09** | 数据与预处理 | `mn.py` 的训练/验证/测试切分、`app.py` 的 `canvas_to_28()` 五步预处理、`preprocess_compare.py` 对比实验 |
| **CNN-Arch** | 模型结构 | `model.py` 的 `DigitCNN` 结构设计与参数量核算、结构自检 |
| **Eval-Lab** | 评估与对比 | `evaluate.py` 测试集评估与错例分析、`compare_classic.py` 经典算法对比 |
| **Canvas-UI** | 界面与图表 | `app.py` 页面布局、画布交互与概率展示、`make_figs.py` 报告配图 |

## 版本历史

| 版本 | 日期 | 主要内容 | 画布输入准确率 | 对比上一版 |
| --- | --- | --- | --- | --- |
| [v1.0.1](CHANGELOG.md#101---2026-12-21) | 2026-12-21 | 新增 Windows 一键启动脚本 `启动.bat`，补充双平台启动说明 | 92.60% | [v1.0.0…v1.0.1](https://github.com/ZHSJQ/0-9digital-recognition/compare/v1.0.0...v1.0.1) |
| [v1.0.0](CHANGELOG.md#100---2026-12-07) | 2026-12-07 | 文档定稿：README 重写、CHANGELOG、MIT 许可，正式发布 | 92.60% | [v0.8.0…v1.0.0](https://github.com/ZHSJQ/0-9digital-recognition/compare/v0.8.0...v1.0.0) |
| v0.8.0 | 2026-12-06 | 一键启动脚本 `启动.command`，补全 matplotlib / scikit-learn 依赖 | 92.60% | [v0.7.0…v0.8.0](https://github.com/ZHSJQ/0-9digital-recognition/compare/v0.7.0...v0.8.0) |
| v0.7.0 | 2026-12-06 | 报告配图脚本 `make_figs.py`（样本图、训练曲线、概率分布） | 92.60% | [v0.6.0…v0.7.0](https://github.com/ZHSJQ/0-9digital-recognition/compare/v0.6.0...v0.7.0) |
| v0.6.0 | 2026-12-05 | 三套预处理对比实验 `preprocess_compare.py`：82.60% → 87.80% → 92.60% | 92.60% | [v0.5.0…v0.6.0](https://github.com/ZHSJQ/0-9digital-recognition/compare/v0.5.0...v0.6.0) |
| v0.5.0 | 2026-12-04 | 经典算法对比 `compare_classic.py`：KNN / 逻辑回归 / 随机森林 / SVM vs CNN | 92.60% | [v0.4.0…v0.5.0](https://github.com/ZHSJQ/0-9digital-recognition/compare/v0.4.0...v0.5.0) |
| v0.4.0 | 2026-12-03 | 测试集评估 `evaluate.py`：98.98%、混淆矩阵、24 张最自信错例 | 92.60% | [v0.3.0…v0.4.0](https://github.com/ZHSJQ/0-9digital-recognition/compare/v0.3.0...v0.4.0) |
| v0.3.0 | 2026-12-02 | 重写画布预处理（裁剪 → 等比缩放 → 居中），空画布拦截与置信度提示 | 92.60%（+4.8） | [v0.2.0…v0.3.0](https://github.com/ZHSJQ/0-9digital-recognition/compare/v0.2.0...v0.3.0) |
| v0.2.0 | 2026-11-25 | 抽出 `model.py` 共用结构；验证集、逐轮评估、保存最优权重；统一归一化 | 87.80%（+5.2） | [v0.1.0…v0.2.0](https://github.com/ZHSJQ/0-9digital-recognition/compare/v0.1.0...v0.2.0) |
| v0.1.0 | 2026-11-18 | 首个可运行版本：CNN 训练脚本 + Streamlit 画布页面 | 82.60% | 首个版本 |

**逐版本对比**：上表「对比上一版」直接指向 GitHub 的两个标签对比页，可以逐行查看每个版本新增或修改了哪些文件；也可以在仓库的 [Compare 页面](https://github.com/ZHSJQ/0-9digital-recognition/compare) 任选两个标签做跨版本对比。

完整更新记录见 [CHANGELOG.md](CHANGELOG.md)，每个版本条目顶部同样附有与上一版的对比链接。

## 许可

本项目基于 [MIT License](LICENSE) 开源，仅用于课程学习与交流。MNIST 数据集版权归原出处（Yann LeCun 等）所有。
