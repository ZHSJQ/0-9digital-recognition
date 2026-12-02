# -*- coding: utf-8 -*-
"""
app.py —— 手写数字识别网页应用（Streamlit）

启动方式：
    streamlit run app.py
浏览器会自动打开 http://localhost:8501，在画布上写 0~9，点 Predict 看结果。

页面分工：
    左边一块 300×300 的画布，负责“收数据”
    右边一块显示识别结果和 10 个数字的概率分布
    底下（可展开）显示预处理每一步的中间图，答辩时用来解释“画的东西怎么变成 28×28”
"""

import base64
import io

import numpy as np
import streamlit as st
import torch
import torchvision.transforms as transforms
from PIL import Image
from streamlit_drawable_canvas import st_canvas

from model import DigitCNN  # 与训练脚本共用同一份结构，避免两边写不一样导致加载失败

# ---------------------------------------------------------------- #
# 0. 页面基本设置
# ---------------------------------------------------------------- #
st.set_page_config(page_title="Handwritten Digit Recognition", layout="centered")
st.title("✍️ 手写数字识别（MNIST）")
st.write("在下面的画布上写一个 0~9 的数字，点击 **Predict**，模型会给出预测结果和概率分布。")

# 归一化参数必须和 mn.py 训练时保持完全一致，否则输入分布对不上，识别率会明显下降。
MNIST_MEAN, MNIST_STD = (0.1307,), (0.3081,)

# ---------------------------------------------------------------- #
# 1. 加载训练好的模型
# ---------------------------------------------------------------- #
@st.cache_resource  # 缓存模型，避免每次点按钮都重新读一遍权重文件
def load_model(path="./mnist_cnn.pth"):
    m = DigitCNN()
    m.load_state_dict(torch.load(path, map_location="cpu"))
    m.eval()  # 评估模式：关掉训练时才需要的机制
    return m


model = load_model()

# ---------------------------------------------------------------- #
# 2. 画布
# ---------------------------------------------------------------- #
# 用 session_state 存一个编号，点“清空”时编号 +1，
# 画布组件的 key 一变，Streamlit 就会把它当成新组件重建，从而达到清空效果。
if "canvas_id" not in st.session_state:
    st.session_state.canvas_id = 0

_canvas_kwargs = dict(
    fill_color="white",        # 画布底色白
    stroke_width=15,           # 笔迹粗细，太细模型看不清，太粗会糊成一团
    stroke_color="black",      # 笔迹黑（MNIST 是黑底白字，后面会整体反色）
    background_color="white",
    width=300,
    height=300,
    drawing_mode="freedraw",
    key=f"canvas_{st.session_state.canvas_id}",
)

col_canvas, col_tip = st.columns([1, 1])
with col_canvas:
    try:
        # 0.11 之后的版本为了省带宽，默认只存一个 base64 的图片地址，
        # 必须显式要求才把 image_data 算出来，否则一访问就抛 RuntimeError。
        canvas_result = st_canvas(return_image_data=True, **_canvas_kwargs)
    except TypeError:
        # 老版本（0.9.x）没有这个参数，默认就会返回 image_data
        canvas_result = st_canvas(**_canvas_kwargs)

with col_tip:
    st.markdown("**使用提示**")
    st.markdown(
        "- 数字尽量写在画布**中央**，写大一点\n"
        "- 笔画清楚，不要连笔太多\n"
        "- 模型没见过画布这种粗笔迹，写得太小容易认错"
    )
    if st.button("🧹 清空画布"):
        st.session_state.canvas_id += 1  # 换 key = 换一块新画布
        st.rerun()

# ---------------------------------------------------------------- #
# 3. 图像预处理：把 300×300 的画布图变成 MNIST 风格的 28×28
# ---------------------------------------------------------------- #
def canvas_to_28(img_rgba):
    """把画布截图处理成模型能吃的 28×28 灰度图。

    分五步，每一步都和 MNIST 原始数据的制作方式对齐：
        ① 转灰度：只要灰度信息，丢掉颜色通道
        ② 反色：画布是白底黑字，MNIST 是黑底白字，必须反过来
        ③ 裁剪：找出笔迹的外接矩形，把四周大片空白切掉
           —— 不裁的话，数字在 300×300 里只占中间一小块，缩到 28×28 后笔画会细得几乎看不见
        ④ 等比缩放：把笔迹缩放到长边 20 像素（MNIST 官方做法）
        ⑤ 居中填充：把 20×20 的笔迹贴到 28×28 的黑底正中间，四周留 4 像素边距

    返回：(28×28 的 PIL 灰度图 或 None, 中间步骤字典)
    """
    gray = img_rgba.convert("L")                    # ① 灰度
    arr = 255 - np.array(gray)                      # ② 反色：黑底白字

    ys, xs = np.nonzero(arr > 50)                   # ③ 找亮度超过阈值（就是笔画）的像素
    if len(xs) == 0:                                # 一个笔画都没有 → 空画布
        return None, {}

    x0, x1 = xs.min(), xs.max()
    y0, y1 = ys.min(), ys.max()
    crop = arr[y0:y1 + 1, x0:x1 + 1]                # 切出笔迹外接矩形
    box_w, box_h = x1 - x0 + 1, y1 - y0 + 1

    # ④ 等比缩放：长边缩到 20，短边按同样比例缩，保证数字不变形
    scale = 20.0 / max(box_w, box_h)
    new_w = max(1, int(round(box_w * scale)))
    new_h = max(1, int(round(box_h * scale)))
    crop_img = Image.fromarray(crop).resize((new_w, new_h), Image.LANCZOS)

    # ⑤ 贴到 28×28 黑底中央
    canvas28 = Image.new("L", (28, 28), 0)
    canvas28.paste(crop_img, ((28 - new_w) // 2, (28 - new_h) // 2))

    steps = {"反色后的画布": arr, "裁剪出的笔迹": crop, "缩放并居中的 28×28": np.array(canvas28)}
    return canvas28, steps


# 与训练脚本一致的标准化：先转张量（0~1），再按 MNIST 的均值方差标准化
to_tensor = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize(MNIST_MEAN, MNIST_STD),
])


def predict(img_rgba):
    """返回 (预测数字, 10 个类的概率, 预处理中间步骤)。"""
    img28, steps = canvas_to_28(img_rgba)
    if img28 is None:
        return None, None, steps

    x = to_tensor(img28).unsqueeze(0)   # 加一维 batch：28×28 → 1×1×28×28
    with torch.no_grad():
        logits = model(x)                               # 10 个原始得分
        probs = torch.softmax(logits, dim=1).squeeze()  # 转成概率，总和为 1
    return int(probs.argmax()), probs.numpy(), steps


def read_canvas_image(canvas_result):
    """从画布结果里取出 PIL 图像。

    为什么要单独写一个函数：streamlit-drawable-canvas 在 0.11 版本之后改了
    取图方式——默认只返回一个 base64 的图片地址，必须给 st_canvas 传
    return_image_data=True 才会算出 image_data，否则一访问就抛 RuntimeError。
    这里把新老两种取法都兜住，换个版本也不会崩。
    """
    if canvas_result is None:
        return None

    # 路线一：直接读 image_data（新版传了参数、或老版本默认就有）
    try:
        data = canvas_result.image_data
    except Exception:
        data = None
    if data is not None:
        return Image.fromarray(np.asarray(data, dtype="uint8"))

    # 路线二：拿 base64 地址自己解码，兼容只给 url 的版本
    try:
        url = canvas_result.image_data_url
    except Exception:
        url = None
    if url:
        try:
            b64 = url.split(";base64,", 1)[-1]
            return Image.open(io.BytesIO(base64.b64decode(b64))).convert("RGBA")
        except Exception:
            return None

    return None


# ---------------------------------------------------------------- #
# 4. 交互：点按钮出结果
# ---------------------------------------------------------------- #
if st.button("🔍 Predict", type="primary"):
    img = read_canvas_image(canvas_result)

    if img is None:
        st.warning("画布是空的，先写个数字吧。")
    else:
        pred, probs, steps = predict(img)

        if pred is None:
            st.warning("没有检测到笔画，请在画布上写一个数字。")
        else:
            left, right = st.columns([1, 1.4])
            with left:
                st.image(img, caption="你画的图", width=180)
                st.image(steps["缩放并居中的 28×28"], caption="送进模型的 28×28", width=120, clamp=True)
            with right:
                st.markdown(f"## 识别结果：**{pred}**")
                st.caption(f"把握度：{probs[pred] * 100:.1f}%")

                # 概率分布柱状图：键是 0~9，值是概率，一眼能看出模型有多笃定
                st.bar_chart({str(i): float(probs[i]) for i in range(10)})

                # 前二名的差距，用来提示“这张图是不是本来就有歧义”
                top2 = np.argsort(probs)[::-1][:2]
                if probs[top2[0]] - probs[top2[1]] < 0.3:
                    st.info(f"模型在 {top2[0]} 和 {top2[1]} 之间犹豫，可能是写得太潦草了。")

        # 展开区：展示预处理每一步，答辩时可以直接指着讲
        if steps:
            with st.expander("查看预处理每一步"):
                cols = st.columns(len(steps))
                for c, (name, im) in zip(cols, steps.items()):
                    with c:
                        st.image(im, caption=name, clamp=True)

st.divider()
st.caption("模型：2 层卷积 + 2 层全连接的 CNN，训练数据 MNIST，测试集准确率见报告。")