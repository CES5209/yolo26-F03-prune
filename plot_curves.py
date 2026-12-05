# -*- coding: utf-8 -*-
r"""随时查看某个 run 的训练曲线：重新画图并打印文字摘要（训练进行中也可以用）。

用法（激活虚拟环境后，在项目根目录执行）：
  python plot_curves.py                       # 最新的一个 run
  python plot_curves.py artifacts/01_sparsify
"""
import argparse
from pathlib import Path

import curves
from common import ARTIFACTS


def latest_run():
    files = sorted(ARTIFACTS.glob("*/results.csv"), key=lambda p: p.stat().st_mtime, reverse=True)
    return files[0].parent if files else None


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run_dir", nargs="?", help="run 目录；缺省取 artifacts 下最新的一个")
    args = parser.parse_args()
    run_dir = Path(args.run_dir) if args.run_dir else latest_run()
    if run_dir is None or not (run_dir / "results.csv").is_file():
        raise SystemExit("没有找到任何 results.csv；训练至少跑完一轮才会有曲线。")

    print(f"run: {run_dir}")
    print(curves.describe(run_dir))
    extra = curves.describe_extras(run_dir)
    if extra:
        print(f"[{curves.EXTRA_TAG}] {extra}")
    for path in curves.plot_run(run_dir):
        print(f"已写出: {path}")


if __name__ == "__main__":
    main()
