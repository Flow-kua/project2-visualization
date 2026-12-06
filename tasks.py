"""Iris 分类结果的绘图函数。训练和数据划分由 main.py 负责。"""

import numpy as np

SPECIES = {
    "setosa": "山鸢尾",
    "versicolor": "变色鸢尾",
    "virginica": "维吉尼亚鸢尾",
}
CLASS_COLORS = ("#2470a0", "#ba601f", "#6550a1")
REGION_COLORS = ("#d5e9f5", "#fae0c7", "#e6def5")
PROB_LEVELS = np.linspace(0, 1, 21)
PROB_TICKS = np.linspace(0, 1, 6)
PROB_LABEL = "维吉尼亚鸢尾的预测概率"
PETAL_LENGTH = "花瓣长度 (cm)"
PETAL_WIDTH = "花瓣宽度 (cm)"
SEPAL_WIDTH = "萼片宽度 (cm)"


def plot_regions(ax, xx, yy, region, X, y):
    """在预测区域上叠加真实带标签样本。"""
    # 类别编号是 0、1、2，色块的分界取相邻编号的中点。
    ax.contourf(xx, yy, region, levels=[-0.5, 0.5, 1.5, 2.5], colors=REGION_COLORS)
    for label, name in enumerate(SPECIES.values()):
        points = X[y == label]
        ax.scatter(
            points[:, 0], points[:, 1], s=24, color=CLASS_COLORS[label],
            edgecolors="white", linewidths=0.4, label=name,
        )

    ax.set(xlim=(xx.min(), xx.max()), ylim=(yy.min(), yy.max()),
           xlabel=PETAL_LENGTH, ylabel=PETAL_WIDTH)
    ax.legend(title="实测物种", loc="upper left")


def plot_probabilities(axes, xx, yy, probabilities, class_names):
    """按模型的类别顺序绘制各物种的概率。"""
    for index, (ax, name) in enumerate(zip(axes, class_names)):
        # 最后一维是类别，取出后每一层都与坐标网格同形。
        field = ax.contourf(
            xx, yy, probabilities[..., index], levels=PROB_LEVELS, cmap="viridis",
        )
        ax.set(title=SPECIES.get(name, name), xlabel=PETAL_LENGTH, ylabel=PETAL_WIDTH)
        ax.figure.colorbar(field, ax=ax, ticks=PROB_TICKS, label="预测概率")


def _limits_3d(X):
    # 给边缘的实测点留一点空白，两张三维图复用同一组范围。
    margin = 0.05 * np.ptp(X, axis=0)
    return X.min(axis=0) - margin, X.max(axis=0) + margin


def _format_3d(ax, lower, upper):
    ax.set(xlabel=SEPAL_WIDTH, ylabel=PETAL_LENGTH, zlabel=PETAL_WIDTH,
           xlim=(lower[0], upper[0]), ylim=(lower[1], upper[1]), zlim=(lower[2], upper[2]))
    ax.view_init(elev=24, azim=-60)


def _virginica_probability(model, points):
    # 二分类器的 classes_ 是 [1, 2]，编号 2 表示维吉尼亚鸢尾。
    column = list(model.classes_).index(2)
    return model.predict_proba(points)[:, column]


def plot_boundary_3d(ax, model, X, y):
    """绘制二分类逻辑回归的等概率平面和实测样本。"""
    lower, upper = _limits_3d(X)
    weights = model.coef_[0]
    bias = model.intercept_[0]

    # P = 0.5 时线性分数为 0。用绝对值最大的系数对应的坐标求解。
    solved = np.argmax(np.abs(weights))
    first, second = [axis for axis in range(3) if axis != solved]
    u, v = np.meshgrid(
        np.linspace(lower[first], upper[first], 60),
        np.linspace(lower[second], upper[second], 60),
    )
    plane = [None] * 3
    plane[first], plane[second] = u, v
    value = -(weights[first] * u + weights[second] * v + bias) / weights[solved]
    inside = (lower[solved] <= value) & (value <= upper[solved])
    plane[solved] = np.where(inside, value, np.nan)
    ax.plot_surface(*plane, color="#758498", alpha=0.32, linewidth=0, shade=False,
                    rcount=60, ccount=60)

    for label, species in ((1, "versicolor"), (2, "virginica")):
        ax.scatter(*X[y == label].T, color=CLASS_COLORS[label], s=22,
                   edgecolors="white", linewidths=0.35, depthshade=False,
                   label=SPECIES[species])
    _format_3d(ax, lower, upper)
    ax.set_title("三维决策边界（平面上预测概率为 0.5）")
    ax.legend(loc="upper left")


def plot_probability_3d(ax, model, X, y):
    """按维吉尼亚鸢尾的预测概率给三维探测点着色。"""
    lower, upper = _limits_3d(X)
    grid = np.meshgrid(
        np.linspace(lower[0], upper[0], 11),
        np.linspace(lower[1], upper[1], 15),
        np.linspace(lower[2], upper[2], 11),
        indexing="ij",
    )
    # 每一行是一组原始单位的特征，顺序与二分类器训练时相同。
    points = np.column_stack([coord.ravel() for coord in grid])
    q = _virginica_probability(model, points)
    dots = ax.scatter(*points.T, c=q, cmap="viridis", vmin=0, vmax=1, s=8,
                      linewidths=0, depthshade=False)
    ax.scatter(*X.T, s=16, facecolors="none", edgecolors="#282828",
               linewidths=0.45, depthshade=False, label="实测样本")
    _format_3d(ax, lower, upper)
    ax.set_title("三维概率探测点")
    ax.legend(loc="upper left")
    ax.figure.colorbar(dots, ax=ax, shrink=0.8, pad=0.12, ticks=PROB_TICKS, label=PROB_LABEL)


def plot_probability_slices(axes, model, X):
    """固定三个萼片宽度，比较花瓣平面内的 0.5 边界。"""
    lower, upper = _limits_3d(X)
    length, width = np.meshgrid(
        np.linspace(lower[1], upper[1], 140),
        np.linspace(lower[2], upper[2], 120),
    )
    # 取实测萼片宽度的分位数，所有切片查询相同的花瓣尺寸组合。
    sepal_widths = np.quantile(X[:, 0], [0.1, 0.5, 0.9])
    for ax, sepal in zip(axes, sepal_widths):
        points = np.column_stack(
            (np.full(length.size, sepal), length.ravel(), width.ravel()),
        )
        q = _virginica_probability(model, points).reshape(length.shape)
        field = ax.contourf(length, width, q, levels=PROB_LEVELS, cmap="viridis")
        ax.contour(length, width, q, levels=[0.5], colors="#202020",
                   linestyles="--", linewidths=1.5)
        ax.set(title=f"萼片宽度 {sepal:.2f} cm", xlabel=PETAL_LENGTH, ylabel=PETAL_WIDTH)
    axes[0].figure.colorbar(field, ax=axes, ticks=PROB_TICKS, label=PROB_LABEL)


def draw_frame(ax, state, grid, shape, X, y):
    """课程模板为训练状态回放保留的可选接口。"""
    raise NotImplementedError("本项目使用概率切片作为扩展")
