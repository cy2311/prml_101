# PRML 101 · 用编程把 Bishop 吃透

> 一份边写边跑的 PRML 精读笔记。配套代码见 `notebooks/`，本文是总纲与第 1 章详解。

## 这是什么

[PRML](https://www.microsoft.com/en-us/research/uploads/prod/2006/01/Bishop-Pattern-Recognition-and-Machine-Learning-2006.pdf)（Bishop, *Pattern Recognition and Machine Learning*）是机器学习经典教材。这本书"看"和"算"是两回事——很多结论盯着公式半天，不如写二十行代码跑一下来得透。

本仓库的做法：**每一章一个 Jupyter Notebook，文字讲解 + 公式 + 可运行代码 + 图表混排**，把书里的核心算法和关键图逐一复现。你既能读，也能改参数现场看效果。

## 环境搭建

```bash
git clone https://github.com/YOUR_USERNAME/prml_101.git
cd prml_101
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
jupyter notebook notebooks/ch01_polynomial_curve_fitting.ipynb
```

技术栈：Python 3.13 + numpy / scipy / matplotlib + Jupyter。
（注：本仓库图表含中文，notebook 导入单元已配置中文字体，正常显示无需额外操作。）

## 怎么用这些 notebook

- **运行单元格**：`Shift + Enter`
- **改代码**：双击单元格编辑，改完重跑，立刻看新图
- **整本跑通验证**：

```bash
jupyter nbconvert --execute --to notebook --inplace notebooks/ch01_polynomial_curve_fitting.ipynb
```

---

## 第 1 章详解：多项式曲线拟合

### 1. 数据：带噪声的正弦

用一条正弦曲线叠高斯噪声当"真相"：

$$t = \sin(2\pi x) + \varepsilon, \quad \varepsilon \sim \mathcal{N}(0, \beta^{-1})$$

噪声精度 $\beta = 11.1$（噪声标准差约 0.3）。生成一份小训练集（N=10）和一大份测试集（N=100）。

### 2. 模型：多项式 + 特征矩阵（design matrix）

$M$ 阶多项式对**单个**输入 $x$ 的预测：

$$y(x,\mathbf{w}) = w_0 + w_1 x + w_2 x^2 + \dots + w_M x^M$$

把每个样本 $x_n$ 映射成一个特征向量 $\boldsymbol{\phi}(x_n) = (1,\ x_n,\ x_n^2,\ \dots,\ x_n^{\,M})$，所有样本上下摞起来得到**特征矩阵** $\Phi$（一个 $N\times(M{+}1)$ 的矩阵）。预测全部 $N$ 个点就是一次矩阵乘法：

$$\mathbf{y} = \Phi\,\mathbf{w}$$

一句话：特征矩阵把"输入怎么变换"和"权重"分开，预测 = 特征矩阵 × 权重。

> 注：统计/原书里这叫 **design matrix（设计矩阵）**，名字来自"实验设计"（行=你在哪些输入上观测，列=你用哪些基函数）。本仓库按中文习惯统一称"特征矩阵"，首次出现处保留对照。

### 3. 最小二乘的解析解（正规方程）

损失 = 误差平方和。令梯度为 0，得到著名的正规方程：

$$\mathbf{w}^* = (\Phi^\top\Phi)^{-1}\Phi^\top\mathbf{t}$$

工程上用 `np.linalg.solve` 解 $(\Phi^\top\Phi)\mathbf{w} = \Phi^\top\mathbf{t}$，比直接求逆数值更稳定。

### 4. 过拟合：阶数 M 越高越好吗？

用 $M = 0,1,3,9$ 分别拟合。$M=9$ 已经把训练噪声都背下来了——训练误差极低、曲线却扭曲，这就是**过拟合**。

### 5. 模型选择：用测试误差挑 M

训练误差随 $M$ 单调下降；测试误差呈 **U 形**——太小欠拟合、太大过拟合。所以复杂度要靠留出测试集（或交叉验证）来选，这正是 1.3 节的核心思想。

### 6. 正则化（Ridge / 权重衰减）

在损失里加一个权重惩罚项，限制系数别太大：

$$E(\mathbf{w}) = \frac{1}{2}\sum_n (t_n - y_n)^2 + \frac{\lambda}{2}\lVert\mathbf{w}\rVert^2$$

正规方程变成 $\mathbf{w}^* = (\lambda I + \Phi^\top\Phi)^{-1}\Phi^\top\mathbf{t}$。$\lambda$ 越大拟合越平滑。看 $M=9$ 在 $\lambda = 0,\ 10^{-3},\ 1$ 下的表现即可直观感受。

### 7. 贝叶斯线性回归（雏形）

给权重一个高斯先验 $p(\mathbf{w}) = \mathcal{N}(\mathbf{0},\ \alpha^{-1}I)$，后验也是高斯：

$$S_N^{-1} = \alpha I + \beta\Phi^\top\Phi, \qquad \mathbf{m}_N = \beta S_N\Phi^\top\mathbf{t}$$

预测分布：

$$p(t\mid x,\mathbf{t}) = \mathcal{N}\!\bigl(\mathbf{m}_N^\top\boldsymbol{\phi}(x),\ \sigma^2(x)\bigr), \quad \sigma^2(x) = \frac{1}{\beta} + \boldsymbol{\phi}(x)^\top S_N\boldsymbol{\phi}(x)$$

两个要点：

1. **先验精度 $\alpha$ 本身就在做正则化**——$\alpha\to\infty$ 等价于 $\lambda\to\infty$；
2. 贝叶斯预测还**自带不确定性**：数据稀疏的地方，置信带自动变宽。

### 本章要点速记

| 方法 | 关键点 |
|------|--------|
| 最小二乘 | 正规方程，简单但易过拟合 |
| 留出测试集 | 用测试误差做模型选择 |
| Ridge | $\lambda$ 控制复杂度 |
| 贝叶斯线性模型 | $\alpha$ 自动正则 + 给出预测不确定性 |

---

## 路线图（按书推进）

- [x] 第 1 章 · 多项式曲线拟合（最小二乘 / 过拟合 / 正则化 / 贝叶斯线性模型雏形）
- [ ] 第 2 章 · 概率分布（高斯、指数族、共轭先验）
- [ ] 第 3 章 · 贝叶斯线性回归与证据近似（自动选 $\alpha,\beta$）
- [ ] 第 4 章 · 贝叶斯模型比较
- [ ] 第 5 章 · 神经网络
- [ ] 第 6 章 · 核方法（SVM、高斯过程）
- [ ] 第 7 章 · 稀疏核机
- [ ] 第 8 章 · 图模型推断
- [ ] 第 9 章 · 混合模型与 EM
- [ ] 第 10 章 · 变分推断
- [ ] 第 11 章 · 采样方法（MCMC）
- [ ] 第 12 章 · 连续隐变量（PCA、FA）
- [ ] 第 13 章 · 顺序数据（HMM、LDS）
- [ ] 第 14 章 · 组合模型（Boosting、集成）

## 约定

- **术语**：design matrix 一律写作"特征矩阵"。
- **中文图表**：每个 notebook 的导入单元已配置 `plt.rcParams['font.sans-serif']`（含 PingFang SC）+ `axes.unicode_minus = False`，否则中文会成方框。
- **语言**：讲解用中文，代码注释中英混用。

## 许可证

学习用途，引用请注明出处（Bishop, 2006）。
