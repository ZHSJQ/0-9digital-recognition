# 更新日志（Changelog）

本项目的所有重要变更都记录在此文件中，格式参考 [Keep a Changelog](https://keepachangelog.com/zh-CN/1.1.0/)，版本号遵循 [语义化版本](https://semver.org/lang/zh-CN/)。

## [1.0.1] - 2026-12-21

> 对比上一版：[v1.0.0...v1.0.1](https://github.com/ZHSJQ/0-9digital-recognition/compare/v1.0.0...v1.0.1)

补齐 Windows 下的启动体验，明确适用环境。

### 新增

- `启动.bat`：Windows 一键启动脚本，与 `启动.command` 功能对应——优先使用 `.venv\Scripts\python.exe`，否则调用系统 `python`；缺少 `streamlit` / `torch` 时自动通过清华镜像安装依赖，然后启动 `streamlit run app.py` 并自动打开浏览器
- README 补充双平台一键启动说明表、Windows 手动命令、适用操作系统行与项目结构条目

### 变更

- README、CHANGELOG 版本号更新为 v1.0.1

## [1.0.0] - 2026-12-07

> 对比上一版：[v0.8.0...v1.0.0](https://github.com/ZHSJQ/0-9digital-recognition/compare/v0.8.0...v1.0.0)

课程实践报告定稿，正式发布。

### 变更

- `README.md` 全面重写：项目简介与徽章、效果总览与配图、功能特性、环境要求、快速开始、项目结构、实验与脚本说明、常见问题、已知局限、贡献者分工表、版本历史
- `CHANGELOG.md`：整理并补全 v0.1.0 ~ v1.0.0 全部版本的更新记录
- 新增 `LICENSE`（MIT License）
- 统一文档中的指标口径：测试集 98.98%（10000 张，错 102 张）、画布输入 92.60%（500 张模拟样本）

## [0.8.0] - 2026-12-06

> 对比上一版：[v0.7.0...v0.8.0](https://github.com/ZHSJQ/0-9digital-recognition/compare/v0.7.0...v0.8.0)

补齐运行体验与依赖声明。

### 新增

- `启动.command`：macOS 一键启动脚本，自动查找项目虚拟环境或系统 Python，缺依赖时自动安装并启动 Streamlit
- `requirements.txt` 补全 `matplotlib`、`scikit-learn`，并按用途分组注释

## [0.7.0] - 2026-12-06

> 对比上一版：[v0.6.0...v0.7.0](https://github.com/ZHSJQ/0-9digital-recognition/compare/v0.6.0...v0.7.0)

生成报告与 README 所需的全部配图。

### 新增

- `make_figs.py`：生成 MNIST 样本图（0~9 各一张）、训练曲线（损失 / 训练准确率 / 验证准确率）、单张测试图的 10 类概率分布图
- 配图：`figs/mnist_samples.png`、`figs/train_curve.png`、`figs/prob_bar.png`

## [0.6.0] - 2026-12-05

> 对比上一版：[v0.5.0...v0.6.0](https://github.com/ZHSJQ/0-9digital-recognition/compare/v0.5.0...v0.6.0)

量化画布预处理各步骤对实际识别率的影响（报告第四章核心实验）。

### 新增

- `preprocess_compare.py`：用 500 张模拟画布输入对比三套预处理
  - A 旧版：整图缩放 + 0.5 归一化 → 82.60%
  - B 只修归一化 → 87.80%
  - C 新版：裁剪 + 居中 + 正确归一化 → 92.60%
- 结果与配图：`preprocess_result.json`、`figs/preprocess_steps.png`

## [0.5.0] - 2026-12-04

> 对比上一版：[v0.4.0...v0.5.0](https://github.com/ZHSJQ/0-9digital-recognition/compare/v0.4.0...v0.5.0)

回应题目「经典机器学习算法实践」要求，补充横向对比。

### 新增

- `compare_classic.py`：同一起跑线（10000 张训练 / 2000 张测试）对比 KNN、逻辑回归、随机森林、SVM 与 CNN

| 算法 | 测试准确率 | 训练耗时 | 预测耗时 |
| --- | --- | --- | --- |
| KNN (k=3) | 93.95% | 0.00 s | 0.54 s |
| 逻辑回归 | 90.70% | 6.94 s | 0.04 s |
| 随机森林 (100 棵) | 95.15% | 3.61 s | 0.05 s |
| SVM (RBF 核) | 96.50% | 4.99 s | 2.32 s |
| CNN（本项目） | 97.85% | 50.45 s | 0.47 s |

- 结果与配图：`classic_result.json`、`figs/compare_models.png`

## [0.4.0] - 2026-12-03

> 对比上一版：[v0.3.0...v0.4.0](https://github.com/ZHSJQ/0-9digital-recognition/compare/v0.3.0...v0.4.0)

建立完整的测试集评估体系。

### 新增

- `evaluate.py`：在 10000 张测试图上评估整体准确率（98.98%，错 102 张）、各类别准确率，绘制 10×10 混淆矩阵热图，并挑出「模型最自信却答错」的 24 张错例
- 结果与配图：`eval_result.json`、`figs/confusion_matrix.png`、`figs/misclassified.png`

### 实验结果

- 测试集最易混淆的三组：9→7（7 张）、6→0（6 张）、3→5（5 张）
- 最差类别为 9（97.82%），最好为 0（99.90%）

## [0.3.0] - 2026-12-02

> 对比上一版：[v0.2.0...v0.3.0](https://github.com/ZHSJQ/0-9digital-recognition/compare/v0.2.0...v0.3.0)

重写画布预处理，解决「MNIST 上很准、真人写出来认不对」的问题。

### 修复

- **画布预处理**：`canvas_to_28()` 由「整图缩放到 28×28 + 反色」改为五步流程——转灰度 → 反色 → 裁剪笔迹外接矩形 → 等比缩放到长边 20 像素 → 居中贴到 28×28 黑底；画布输入识别率 87.80% → 92.60%
- **空画布误预测**：空白画布 `image_data` 并非空值，改为检测笔画像素数，为 0 时提示「没有检测到笔画」

### 新增

- 识别结果页增加「前二名差距」提示：当第一名与第二名概率差小于 30% 时提醒模型在犹豫
- 「查看预处理每一步」展开区，可直观看到反色、裁剪、居中后的中间图
- 画布「清空」按钮与右侧使用提示
- README 补充「预处理为什么这么麻烦」一节

## [0.2.0] - 2026-11-25

> 对比上一版：[v0.1.0...v0.2.0](https://github.com/ZHSJQ/0-9digital-recognition/compare/v0.1.0...v0.2.0)

训练管线定型：补齐验证流程，统一训练与推理的输入分布。

### 新增

- `model.py`：抽出 `DigitCNN` 定义，`mn.py` 与 `app.py` 共用，避免改了一处忘另一处导致 `size mismatch`
- 验证集：从 60000 张训练集中按固定种子（42）划出 5000 张做验证，55000 张做训练
- 逐轮评估与日志：每轮记录训练损失、训练准确率、验证准确率，写入 `history.json`
- 最优权重保存：只保存验证集准确率最高的一轮（第 5 轮，验证 98.90%），测试集 98.98%
- `model.py` 支持 `python model.py` 直接打印结构与参数量（206,922）
- 画布「清空」按钮与使用提示

### 修复

- **训练/推理归一化不一致**：训练端由仅 `ToTensor`、推理端由 `Normalize((0.5,), (0.5,))` 统一改为 MNIST 官方统计值 `mean=0.1307, std=0.3081`；画布输入识别率 82.60% → 87.80%

### 变更

- 训练脚本改为命令行参数（`--epochs`、`--batch-size`、`--lr`、`--device`），默认 5 轮 / 64 批 / 学习率 0.001 / Adam

## [0.1.0] - 2026-11-18

> 首个版本：[浏览 v0.1.0 代码](https://github.com/ZHSJQ/0-9digital-recognition/tree/v0.1.0)

首个可运行版本：跑通「训练 CNN → 保存权重 → 网页画布识别」全流程。

### 新增

- `mn.py`：MNIST 数据加载与 CNN 训练脚本，训练 5 轮后保存 `mnist_cnn.pth`
- `app.py`：Streamlit 页面，300×300 画布手写输入，展示预测数字、置信度与 10 类概率柱状图
- `requirements.txt`、`README.md`：基础运行说明

### 已知问题（在后续版本修复）

- 训练只用 `ToTensor`，推理却用 `Normalize((0.5,), (0.5,))` 并 `Resize((28, 28))`，输入分布不一致
- 整图缩放到 28×28 使笔画过细，画布输入识别率仅 82.60%
- `DigitCNN` 在 `mn.py` 与 `app.py` 各写一份，结构难以同步
- 无验证集与测试集评估，每轮只打印最后一个 batch 的 loss
- 保存最后一轮权重而非最优轮次
- 空画布也会给出预测结果
