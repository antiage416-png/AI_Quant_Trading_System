# 출처: investment-analysis app/src/PortfolioOptimizer.py risk_parity_weights @ 12f423d (아이디어만)
# 변경: 원본은 고정 보폭(0.01) 경사 하강을 1000번 돌고 수렴을 확인하지 않는다(일별 공분산이면 기울기가 1e-3 이하라
#       균등 비중에서 거의 움직이지 않는다) → scipy 볼록 최적화로 다시 쓰고, 결과를 최적 조건으로 검사한다.
"""목표 비중 3종 — 기대수익률을 쓰지 않는다(PRD §4.10). 모두 매수만, 합 1.

inverse_vol   1/변동성 비례. 상관을 보지 않는다
erc           모든 종목의 위험 기여도가 같다
min_variance  분산 최소. 종목 상한(max_weight)을 둘 수 있다
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import minimize

from ..risk.metrics import risk_contributions

METHODS = ("inverse_vol", "erc", "min_variance")
TOL = 0.005  # 최적 조건 허용 오차(상대)


class ConvergenceError(ValueError):
    """최적화가 수렴하지 않았다 — 이 비중으로 주문하지 않는다."""


def _check_cov(cov) -> tuple[np.ndarray, np.ndarray]:
    c = np.atleast_2d(np.asarray(cov, dtype="float64"))
    if c.ndim != 2 or c.shape[0] != c.shape[1] or c.shape[0] == 0:
        raise ValueError("공분산 행렬이 정사각이 아닙니다")
    if not np.isfinite(c).all() or not np.allclose(c, c.T, rtol=1e-8, atol=1e-14):
        raise ValueError("공분산 행렬에 비정상 값이 있습니다")
    if (np.diag(c) <= 0).any():
        raise ValueError("변동성이 0 인 종목이 있습니다")
    vol = np.sqrt(np.diag(c))
    corr = c / np.outer(vol, vol)
    if np.linalg.eigvalsh(corr)[0] < 1e-8:
        raise ValueError("수익률이 서로 완전히 겹치는 종목이 있어 비중을 정할 수 없습니다")
    return vol, corr


def inverse_vol(cov) -> np.ndarray:
    vol, _ = _check_cov(cov)
    w = 1 / vol
    return w / w.sum()


def erc(cov) -> np.ndarray:
    """min ½y'Cy − (1/n)Σln y (C = 상관행렬, y = w·σ). 볼록이라 해가 하나다(Maillard·Roncalli·Teiletche 2010)."""
    vol, corr = _check_cov(cov)
    n = len(vol)
    res = minimize(
        lambda y: 0.5 * y @ corr @ y - np.log(y).sum() / n,
        np.full(n, 1 / n),
        jac=lambda y: corr @ y - 1 / (n * y),
        method="L-BFGS-B",
        bounds=[(1e-9, None)] * n,
        options={"maxiter": 2000, "ftol": 1e-15, "gtol": 1e-10},
    )
    w = res.x / vol
    w = w / w.sum()
    # res.success 는 정밀도 한계에서 False 일 수 있으므로 결과 자체(위험 기여도)를 검사한다
    dev = np.abs(risk_contributions(w, np.outer(vol, vol) * corr) * n - 1).max()
    if not np.isfinite(dev) or dev > TOL:
        raise ConvergenceError(f"ERC 수렴 실패: 위험 기여도 편차 {dev:.2%}")
    return w


def min_variance(cov, max_weight: float = 1.0) -> np.ndarray:
    vol, corr = _check_cov(cov)
    n = len(vol)
    cap = min(1.0, float(max_weight))
    if cap * n < 1 - 1e-12:
        raise ValueError(f"종목 상한 {cap:.0%} × {n}종목으로는 합 100% 를 채울 수 없습니다")
    if cap * n < 1 + 1e-9:
        return np.full(n, 1 / n)  # 상한이 곧 균등 비중
    c = np.outer(vol, vol) * corr
    c = c / np.mean(np.diag(c))  # 일별 분산(1e-4)을 1 근처로 — 종료 기준이 의미를 갖게
    res = minimize(
        lambda w: 0.5 * w @ c @ w,
        np.full(n, 1 / n),
        jac=lambda w: c @ w,
        method="SLSQP",
        bounds=[(0.0, cap)] * n,
        constraints={"type": "eq", "fun": lambda w: w.sum() - 1, "jac": lambda w: np.ones(n)},
        options={"maxiter": 1000, "ftol": 1e-14},
    )
    w = np.clip(res.x, 0.0, cap)
    if not np.isfinite(w).all() or abs(w.sum() - 1) > 1e-6:
        raise ConvergenceError(f"최소분산 수렴 실패: {res.message}")
    # 최적 조건(KKT): 비중을 옮길 수 있는 쌍(줄일 수 있는 i, 늘릴 수 있는 j)은 i 의 한계분산 ≤ j 의 한계분산
    g = c @ w
    down, up = w > 1e-5, w < cap - 1e-5
    if down.any() and up.any():
        gap = (g[down].max() - g[up].min()) / max(float(w @ c @ w), 1e-12)
        if gap > TOL:
            raise ConvergenceError(f"최소분산 수렴 실패: 최적 조건 오차 {gap:.2%}")
    return w


def target_weights(method: str, cov, *, max_weight: float = 1.0) -> np.ndarray:
    if method == "inverse_vol":
        return inverse_vol(cov)
    if method == "erc":
        return erc(cov)
    if method == "min_variance":
        return min_variance(cov, max_weight)
    raise ValueError(f"알 수 없는 방식: {method} (가능: {', '.join(METHODS)})")


__all__ = ["METHODS", "ConvergenceError", "erc", "inverse_vol", "min_variance", "target_weights"]
