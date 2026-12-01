# 我的第一个通信模拟
# 路径损耗曲线：自由空间模型 vs 对数距离模型（含阴影衰落）

import numpy as np
import matplotlib.pyplot as plt

C = 3e8  # 光速 (m/s)


def free_space_loss(d, f):
    """自由空间路径损耗 (dB)。d: 距离(m)，f: 频率(Hz)"""
    return 20 * np.log10(d) + 20 * np.log10(f) + 20 * np.log10(4 * np.pi / C)


def log_distance_loss(d, f, n, d0=1.0, sigma=0.0, rng=None):
    """对数距离路径损耗模型 (dB)。
    PL(d) = PL(d0) + 10*n*log10(d/d0) + X_sigma
    n: 路径损耗指数；sigma: 阴影衰落标准差(dB)，0 表示不加阴影
    """
    pl = free_space_loss(d0, f) + 10 * n * np.log10(d / d0)
    if sigma > 0:
        if rng is None:
            rng = np.random.default_rng()
        pl = pl + rng.normal(0, sigma, size=np.shape(d))
    return pl


def main():
    f = 900e6                       # 载频 900 MHz
    d = np.linspace(1, 200, 400)    # 距离 1~200 m
    rng = np.random.default_rng(0)  # 固定随机种子，结果可复现

    plt.figure(figsize=(8, 5))
    plt.plot(d, free_space_loss(d, f), "k--", label="Free space (n=2)")
    for n in (2.5, 3.0, 3.5):
        plt.plot(d, log_distance_loss(d, f, n), label=f"Log-distance, n={n}")

    # 带阴影衰落的"一次测量"（散点）
    pl_shadow = log_distance_loss(d[::8], f, n=3.0, sigma=4.0, rng=rng)
    plt.scatter(d[::8], pl_shadow, s=12, alpha=0.6, label="n=3.0 + shadowing (σ=4 dB)")

    plt.xscale("log")
    plt.xlabel("Distance (m)")
    plt.ylabel("Path loss (dB)")
    plt.title("Path loss vs distance @ 900 MHz")
    plt.grid(True, which="both", alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig("path_loss.png", dpi=150)
    print("已保存 path_loss.png")


if __name__ == "__main__":
    main()