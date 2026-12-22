"""实验只改这个文件。长度用米，角度用弧度。"""
import numpy as np


def predict(p, J, dq):
    # J 的每列表示一个关节转动时，工具点沿 x、y、z 的瞬时变化率。
    # (3,5) @ (5,) 得到一个三维位移。
    return p + J @ dq


def solve_step(J, error, damping=0.015):
    # 找一个关节增量，使 J @ dq 接近期望位移，同时避免过大的转动。
    # 把 3×5 的问题变成一个 3×3 的线性方程，再投回五个关节。
    A = J @ J.T + damping**2 * np.eye(3)
    return J.T @ np.linalg.solve(A, error)


def finite_difference(fk, q, h=1e-5):
    # 五次独立实验。只动一个轴，其余轴保持固定。
    J = np.zeros((3, 5))
    for i in range(5):
        delta = np.zeros(5)
        delta[i] = h
        J[:, i] = (fk(q + delta) - fk(q - delta)) / (2 * h)
    return J
