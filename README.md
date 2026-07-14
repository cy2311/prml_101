# PRML 101

用**编程**的方式把 Bishop 的 *Pattern Recognition and Machine Learning* 吃透：逐章用 Python 实现核心算法、复现书中关键图表与结论，并以 Jupyter Notebook 作为「边讲边写」的学习载体。

👉 详细总纲与第 1 章详解看这里：**[prml_101.md](./prml_101.md)**

## 技术栈

- Python 3.13 + numpy / scipy / matplotlib
- Jupyter Notebook（讲解 · 公式 · 可运行代码 · 图表 混排）

## 快速开始

```bash
git clone https://github.com/YOUR_USERNAME/prml_101.git
cd prml_101
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
jupyter notebook notebooks/ch01_polynomial_curve_fitting.ipynb
```

## 目录结构

```
prml_101/
├── README.md
├── prml_101.md            # 总纲 + 第 1 章详解
├── requirements.txt
├── notebooks/            # 每章一个 notebook
│   └── ch01_polynomial_curve_fitting.ipynb
└── prml/                 # 后续章节复用的算法库（逐步沉淀）
    └── __init__.py
```

## 进度

- [x] 第 1 章 · 多项式曲线拟合（最小二乘 / 过拟合 / 正则化 / 贝叶斯线性模型雏形）
- [ ] 第 2 章起，按路线图推进（见 [prml_101.md](./prml_101.md)）

## 许可证

学习用途，引用请注明出处（Bishop, 2006）。
