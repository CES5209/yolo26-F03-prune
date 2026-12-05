# -*- coding: utf-8 -*-
r"""训练曲线：每个 epoch 结束时自动把 results.csv（以及 extra_metrics.csv）画成图。"""
import csv
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator


def _use_chinese_font():
    from matplotlib import font_manager
    for name in ("Microsoft YaHei", "SimHei", "Noto Sans CJK SC", "PingFang SC", "Arial Unicode MS"):
        try:
            font_manager.findfont(name, fallback_to_default=False)
        except ValueError:
            continue
        plt.rcParams["font.sans-serif"] = [name]
        plt.rcParams["axes.unicode_minus"] = False
        return


_use_chinese_font()

MAP = "metrics/mAP50-95(B)"
SMOOTH = 5

EXTRA_PANELS = [
    ("BN 缩放系数 γ 的分布", "数值", [("gamma_mean", "|γ| 均值", False), ("near_zero_share", "|γ|<0.01 的通道占比", True)]),
    ("BN γ 分位数（看通道差距有没有拉开）", "|γ|",
     [("gamma_p25", "25% 分位（最低 1/4）", False), ("gamma_p50", "50% 中位数", False), ("gamma_p75", "75% 分位", False)]),
    ("验证集 mAP50-95（对照用）", "mAP", [("map50_95", "mAP50-95", False)]),
]
EXTRA_TAG = "稀疏化"


def _number(text):
    try:
        return float(text)
    except (TypeError, ValueError):
        return float("nan")


def read_table(path):
    path = Path(path)
    if not path.is_file() or path.stat().st_size == 0:
        return None
    with path.open(encoding="utf-8", newline="") as stream:
        rows = [{(key or "").strip(): (value or "").strip() for key, value in row.items()}
                for row in csv.DictReader(stream)]
    rows = [row for row in rows if any(row.values())]
    if not rows:
        return None
    return {column: [_number(row.get(column)) for row in rows] for column in rows[0]}


def log_epoch(run_dir, row):
    path = Path(run_dir) / "extra_metrics.csv"
    empty = not path.is_file() or path.stat().st_size == 0
    with path.open("a", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(row))
        if empty:
            writer.writeheader()
        writer.writerow(row)


def last_value(table, column):
    return table[column][-1] if table and column in table and table[column] else float("nan")


def clean(values):
    return [0.0 if math.isnan(value) else value for value in values]


def moving_average(values, window=SMOOTH):
    values, output, total = clean(values), [], 0.0
    for index, value in enumerate(values):
        total += value
        if index >= window:
            total -= values[index - window]
        output.append(total / min(index + 1, window))
    return output


def summarize(table):
    if not table or MAP not in table or not table[MAP]:
        return None
    values = clean(table[MAP])
    best_index = max(range(len(values)), key=lambda i: values[i])
    running_best, peak = [], -float("inf")
    for value in values:
        peak = max(peak, value)
        running_best.append(peak)
    window = 10
    earlier = running_best[-1 - window] if len(running_best) > window else running_best[0]
    return int(clean(table["epoch"])[best_index]), values[best_index], running_best[-1] - earlier


def describe(run_dir):
    result = summarize(read_table(Path(run_dir) / "results.csv"))
    if result is None:
        return "还没有可用的 results.csv"
    best_epoch, best_value, gain = result
    if gain > 0.002:
        trend = "还在涨，加大 epochs 可能有用"
    elif gain > 0.0005:
        trend = "基本平了，再加 epochs 收益有限"
    else:
        trend = "已经平了，加大 epochs 用处不大"
    return (f"best mAP50-95={best_value:.4f}（第 {best_epoch} 轮），"
            f"近 10 轮 best 提升 {gain:+.4f}（{trend}）")


def describe_extras(run_dir):
    table = read_table(Path(run_dir) / "extra_metrics.csv")
    if not table:
        return ""
    parts = []
    for _, _, series in EXTRA_PANELS:
        for column, legend, percent in series:
            value = last_value(table, column)
            if not math.isnan(value):
                parts.append(f"{legend} {value:.1%}" if percent else f"{legend} {value:.4g}")
    return "，".join(parts)


def _line(axis, epochs, values, label):
    values = clean(values)
    axis.plot(epochs, values, linewidth=0.8, alpha=0.35, color="tab:blue")
    axis.plot(epochs, moving_average(values), linewidth=1.8, label=label)


def _min_max(values):
    values = clean(values)
    low, span = min(values), max(values) - min(values)
    return [(value - low) / span for value in values] if span > 0 else [0.0 for _ in values]


def _legend(axis, *others):
    handles, labels = [], []
    for target in dict.fromkeys((axis, *others)):
        target_handles, target_labels = target.get_legend_handles_labels()
        handles += target_handles
        labels += target_labels
    if handles:
        axis.legend(handles, labels, loc="best", fontsize=9)


def _decorate(axis, title):
    axis.set_title(title)
    axis.grid(alpha=0.3)
    axis.set_xlabel("训练轮次")
    axis.xaxis.set_major_locator(MaxNLocator(integer=True))


def _plot_standard(run_dir, table):
    epochs = clean(table["epoch"])
    has = lambda column: column in table and any(not math.isnan(v) for v in table[column])   # noqa: E731
    fig, axes = plt.subplots(2, 3, figsize=(18, 9))

    axis = axes[0][0]
    for column, label in (("metrics/mAP50(B)", "mAP50"), (MAP, "mAP50-95")):
        if has(column):
            _line(axis, epochs, table[column], label)
    result = summarize(table)
    if result:
        best_epoch, best_value, _ = result
        axis.scatter([best_epoch], [best_value], color="red", zorder=5)
        axis.annotate(f"best {best_value:.4f} @ 第{best_epoch}轮", (best_epoch, best_value),
                      textcoords="offset points", xytext=(8, -14), color="red")
    _decorate(axis, "验证集 mAP（越高越好；红点 = best.pt 选中的那一轮）")

    axis = axes[0][1]
    for column, label in (("metrics/precision(B)", "精确率"), ("metrics/recall(B)", "召回率")):
        if has(column):
            _line(axis, epochs, table[column], label)
    _decorate(axis, "验证集精确率 / 召回率")

    axis = axes[0][2]
    losses = [("train/box_loss", "框回归"), ("train/cls_loss", "分类"), ("train/dfl_loss", "dfl")]
    for column, label in losses:
        if has(column):
            _line(axis, epochs, table[column], label)
    if all(value > 0 for column, _ in losses if has(column) for value in clean(table[column])):
        axis.set_yscale("log")
    _decorate(axis, "训练损失（对数坐标，越低越好）")

    axis = axes[1][0]
    if has("train/box_loss") and has(MAP):
        axis.plot(epochs, _min_max(table["train/box_loss"]), linewidth=1.8, color="tab:blue",
                  label="训练框损失（归一化，越低越好）")
        axis.plot(epochs, _min_max(table[MAP]), linewidth=1.8, color="tab:orange",
                  label="验证 mAP50-95（归一化，越高越好）")
    _decorate(axis, "过拟合检查：训练损失还在降、验证 mAP 却往下走 = 过拟合")

    axis = axes[1][1]
    for column, label in (("lr/pg0", "参数组 0"), ("lr/pg1", "参数组 1"), ("lr/pg2", "参数组 2"), ("lr/pg3", "稀疏 BN 组")):
        if has(column):
            axis.plot(epochs, table[column], linewidth=1.5, label=label)
    axis.set_yscale("log")
    _decorate(axis, "学习率（从 warmup_bias_lr 起步的那条是偏置组）")

    axis = axes[1][2]
    if has(MAP):
        values, peak, best = clean(table[MAP]), -float("inf"), []
        for value in values:
            peak = max(peak, value)
            best.append(peak)
        blocks = [(index, best[index] - best[index - 10]) for index in range(10, len(best))]
        axis.bar([index for index, _ in blocks] or [len(best)], [gain for _, gain in blocks] or [0.0], width=6)
    _decorate(axis, "每 10 轮 best mAP50-95 的提升（最后几根接近 0 = 已经收敛）")

    for axis in axes.flat:
        _legend(axis)
    fig.suptitle(f"{Path(run_dir).name}：训练曲线（细线 = 原始值，粗线 = {SMOOTH} 轮滑动平均）", fontsize=14)
    fig.tight_layout()
    fig.savefig(Path(run_dir) / "curves.png", dpi=130)
    plt.close(fig)


def _plot_extra(run_dir, extra):
    fig, axes = plt.subplots(1, len(EXTRA_PANELS), figsize=(6 * len(EXTRA_PANELS), 4.6))
    axes = [axes] if len(EXTRA_PANELS) == 1 else list(axes)
    epochs = clean(extra["epoch"])
    for axis, (title, ylabel, series) in zip(axes, EXTRA_PANELS):
        mixed = any(item[2] for item in series) and any(not item[2] for item in series)
        right = axis.twinx() if mixed else axis
        plotted = []
        for index, (column, legend, percent) in enumerate(series):
            if column in extra:
                values = [value * (100 if percent else 1) for value in clean(extra[column])]
                (right if percent else axis).plot(epochs, values, marker="o", markersize=3, linewidth=1.5,
                                                  label=legend, color=f"C{index}")
                plotted += values
        axis.set_ylabel(ylabel)
        if mixed:
            right.set_ylabel("百分比（%）")
        elif any(item[2] for item in series):
            axis.set_ylabel(ylabel + "（%）")
        if plotted and min(plotted) > 0 and max(plotted) / min(plotted) > 30:
            axis.set_yscale("log")
            axis.set_ylabel(ylabel + "（对数坐标）")
        _decorate(axis, title)
        _legend(axis, right)
    fig.suptitle(f"{Path(run_dir).name}：{EXTRA_TAG}相关的量（每轮验证结束后更新）", fontsize=14)
    fig.tight_layout()
    fig.savefig(Path(run_dir) / "curves_extra.png", dpi=130)
    plt.close(fig)


def plot_run(run_dir):
    run_dir = Path(run_dir)
    table = read_table(run_dir / "results.csv")
    extra = read_table(run_dir / "extra_metrics.csv")
    written = []
    if table:
        _plot_standard(run_dir, table)
        written.append(run_dir / "curves.png")
    if extra:
        _plot_extra(run_dir, extra)
        written.append(run_dir / "curves_extra.png")
    return written
