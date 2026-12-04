# 출처: lumina-invest app/services/formula.py @ 3459717 (DSL 함수·AST 화이트리스트 파서·평가기·정의 checksum·검증)
# 변경:
#   - compute()/preprocess()/backtest() 는 가져오지 않음. 백테스트는 qts.backtest.engine(비용 = config/costs.json)만 쓴다
#     (원본 compute 기본 비용 0bp 문제, preprocess 의 bfill 미래값 채움 문제 제거).
#   - shift 음수·0 금지를 파싱 단계에서 키워드 인자(n=-1)·상수식(0-1)·params 값까지 확장. 실행 단계 검사(_n)도 유지(2중).
#   - 기간 인자는 정수만(원본은 int(2.5)=2 로 조용히 버림).
#   - 조건 값의 NaN 을 False 로 처리(원본 where/not/& 는 NaN.astype(bool)=True 였다).
#   - ml_score 를 예약어로만 등록(PRD F-S1, §4.3 2차 확장점) — 아직 산식에서 쓸 수 없다.
#   - rsi·atr 은 Wilder 평활(ta.py 참고).
"""자유 산식 DSL — 전략 스펙의 entry/exit/indicator 언어 (PRD F-S1).

문자열 산식을 Python AST 로 파싱해 화이트리스트 노드·함수만 허용하고, 한 종목의 OHLCV 시계열(pandas) 위에서
벡터 연산으로 계산한다. 모든 함수는 과거 봉만 참조하는 causal 연산이며(접두사 불변 테스트로 확인),
`shift()` 는 양수(과거)만 허용해 미래 데이터 참조를 막는다.

    entry : crossover(ema(close, 5), ema(close, 20)) and rsi(close, 14) < 60
    exit  : crossunder(ema(close, 5), ema(close, 20)) or rsi(close, 14) > 75
params 는 {"n": 20} 처럼 이름→숫자 매핑으로 산식 안에서 변수처럼 쓴다.
"""

from __future__ import annotations

import ast
import hashlib
import json
import math
from typing import Any

import numpy as np
import pandas as pd

from . import ta


class FormulaError(ValueError):
    pass


MAX_EXPR_LEN = 2000
MAX_NODES = 400
MAX_PERIOD = 500
SERIES_VARS = ("open", "high", "low", "close", "volume")
CONSTANTS = ("True", "False", "pi")
RESERVED_FUTURE = ("ml_score",)  # 2차 확장점(PRD §4.3 ②안). 이름만 예약하고 아직 값은 주지 않는다.


# ── DSL 함수 (모두 causal) ────────────────────────────────────────────────


def _s(x, ref: pd.Series) -> pd.Series:
    """스칼라를 시리즈로 브로드캐스트."""
    if isinstance(x, pd.Series):
        return x
    return pd.Series(float(x), index=ref.index)


def _b(x, ref: pd.Series) -> pd.Series:
    """조건 값 → bool 시리즈. NaN(계산 불가)은 False."""
    s = _s(x, ref)
    if s.dtype == bool:
        return s
    return s.astype("float64").fillna(0.0).ne(0.0)


def _n(v, name: str, lo: int = 1, hi: int = MAX_PERIOD) -> int:
    try:
        f = float(v)
    except (TypeError, ValueError):
        raise FormulaError(f"{name}: 기간은 정수여야 합니다.") from None
    if not math.isfinite(f) or not f.is_integer():
        raise FormulaError(f"{name}: 기간은 정수여야 합니다 (받은 값 {v}).")
    n = int(f)
    if not lo <= n <= hi:
        raise FormulaError(f"{name}: 기간은 {lo}~{hi} 사이여야 합니다 (받은 값 {n}).")
    return n


def _series_arg(x, name):
    if not isinstance(x, pd.Series):
        raise FormulaError(f"{name}: 첫 인자는 시리즈(close 등)여야 합니다.")
    return x


def make_functions(df: pd.DataFrame) -> dict[str, Any]:
    high, low, close = df["high"].astype(float), df["low"].astype(float), df["close"].astype(float)
    volume = df["volume"].astype(float)

    def f_sma(x, n):
        return ta.sma(_series_arg(x, "sma"), _n(n, "sma"))

    def f_ema(x, n):
        return ta.ema(_series_arg(x, "ema"), _n(n, "ema"))

    def f_rsi(x, n=14):
        return ta.rsi(_series_arg(x, "rsi"), _n(n, "rsi", 2))

    def _macd(name, x, f, s, sig):
        return ta.macd(_series_arg(x, name), _n(f, name), _n(s, name), _n(sig, name))

    def f_macd(x, f=12, s=26, sig=9):
        return _macd("macd", x, f, s, sig)[0]

    def f_macd_signal(x, f=12, s=26, sig=9):
        return _macd("macd_signal", x, f, s, sig)[1]

    def f_macd_hist(x, f=12, s=26, sig=9):
        return _macd("macd_hist", x, f, s, sig)[2]

    def f_bb_upper(x, n=20, k=2.0):
        return ta.bollinger(_series_arg(x, "bb_upper"), _n(n, "bb_upper", 2), float(k))[0]

    def f_bb_mid(x, n=20, k=2.0):
        return ta.bollinger(_series_arg(x, "bb_mid"), _n(n, "bb_mid", 2), float(k))[1]

    def f_bb_lower(x, n=20, k=2.0):
        return ta.bollinger(_series_arg(x, "bb_lower"), _n(n, "bb_lower", 2), float(k))[2]

    def f_atr(n=14):
        return ta.atr(high, low, close, _n(n, "atr"))

    def f_std(x, n):
        return _series_arg(x, "std").rolling(_n(n, "std", 2)).std()

    def f_highest(x, n):
        return _series_arg(x, "highest").rolling(_n(n, "highest")).max()

    def f_lowest(x, n):
        return _series_arg(x, "lowest").rolling(_n(n, "lowest")).min()

    def f_sum(x, n):
        return _series_arg(x, "sum").rolling(_n(n, "sum")).sum()

    def f_mean(x, n):
        return f_sma(x, n)

    def f_shift(x, n=1):
        k = _n(n, "shift", 1)  # 0/음수 금지 → 미래 참조 차단(실행 단계 검사)
        return _series_arg(x, "shift").shift(k)

    def f_change(x, n=1):
        return _series_arg(x, "change").diff(_n(n, "change"))

    def f_pct_change(x, n=1):
        x = _series_arg(x, "pct_change")
        k = _n(n, "pct_change")
        return x / x.shift(k).replace(0, np.nan) - 1

    def f_zscore(x, n=20):
        x = _series_arg(x, "zscore")
        k = _n(n, "zscore", 2)
        return (x - x.rolling(k).mean()) / x.rolling(k).std().replace(0, np.nan)

    def f_normalize(x, n=20):
        x = _series_arg(x, "normalize")
        k = _n(n, "normalize", 2)
        lo_, hi_ = x.rolling(k).min(), x.rolling(k).max()
        return (x - lo_) / (hi_ - lo_).replace(0, np.nan)

    def f_rank(x, n=20):
        x = _series_arg(x, "rank")
        k = _n(n, "rank", 2)
        return x.rolling(k).apply(lambda w: (w[:-1] < w[-1]).mean(), raw=True)

    def f_crossover(a, b):
        a, b = _s(a, close), _s(b, close)
        return ((a > b) & (a.shift(1) <= b.shift(1))).fillna(False).astype(bool)

    def f_crossunder(a, b):
        a, b = _s(a, close), _s(b, close)
        return ((a < b) & (a.shift(1) >= b.shift(1))).fillna(False).astype(bool)

    def f_where(cond, a, b):
        return pd.Series(np.where(_b(cond, close), _s(a, close), _s(b, close)), index=close.index)

    def f_abs(x):
        return _s(x, close).abs()

    def f_log(x):
        return np.log(_s(x, close).where(lambda v: v > 0))

    def f_sqrt(x):
        return np.sqrt(_s(x, close).clip(lower=0))

    def f_sign(x):
        return np.sign(_s(x, close))

    def f_clip(x, lo_, hi_):
        return _s(x, close).clip(float(lo_), float(hi_))

    def f_max(a, b):
        return np.maximum(_s(a, close), _s(b, close))

    def f_min(a, b):
        return np.minimum(_s(a, close), _s(b, close))

    def f_nz(x, v=0.0):
        return _s(x, close).fillna(float(v))

    def f_typical():
        return (high + low + close) / 3

    def f_vwap(n=20):
        k = _n(n, "vwap")
        tp = (high + low + close) / 3
        return (tp * volume).rolling(k).sum() / volume.rolling(k).sum().replace(0, np.nan)

    def f_obv():
        return (np.sign(close.diff()).fillna(0) * volume).cumsum()

    def f_barssince(cond):
        c = _b(cond, close).to_numpy()
        out, last = np.full(len(c), np.nan), None
        for i, flag in enumerate(c):
            if flag:
                last = i
            if last is not None:
                out[i] = i - last
        return pd.Series(out, index=close.index)

    return {
        "sma": f_sma,
        "ema": f_ema,
        "rsi": f_rsi,
        "macd": f_macd,
        "macd_signal": f_macd_signal,
        "macd_hist": f_macd_hist,
        "bb_upper": f_bb_upper,
        "bb_mid": f_bb_mid,
        "bb_lower": f_bb_lower,
        "atr": f_atr,
        "std": f_std,
        "highest": f_highest,
        "lowest": f_lowest,
        "sum": f_sum,
        "mean": f_mean,
        "shift": f_shift,
        "change": f_change,
        "pct_change": f_pct_change,
        "zscore": f_zscore,
        "normalize": f_normalize,
        "rank": f_rank,
        "crossover": f_crossover,
        "crossunder": f_crossunder,
        "where": f_where,
        "abs": f_abs,
        "log": f_log,
        "sqrt": f_sqrt,
        "sign": f_sign,
        "clip": f_clip,
        "max": f_max,
        "min": f_min,
        "nz": f_nz,
        "typical": f_typical,
        "vwap": f_vwap,
        "obv": f_obv,
        "barssince": f_barssince,
    }


def _dummy_frame(n: int = 30) -> pd.DataFrame:
    return pd.DataFrame({c: np.linspace(1, 2, n) for c in SERIES_VARS}, index=pd.date_range("2020-01-01", periods=n))


FUNCTION_NAMES: tuple[str, ...] = tuple(make_functions(_dummy_frame()))
RESERVED_NAMES = frozenset((*SERIES_VARS, *CONSTANTS, *FUNCTION_NAMES, *RESERVED_FUTURE))

# 함수별 '기간' 인자의 위치·이름 — shift 등의 정적 검사와 Pine input.int 판정에 쓴다.
PERIOD_ARGS: dict[str, tuple[tuple[int, str], ...]] = {
    "sma": ((1, "n"),),
    "ema": ((1, "n"),),
    "rsi": ((1, "n"),),
    "macd": ((1, "f"), (2, "s"), (3, "sig")),
    "macd_signal": ((1, "f"), (2, "s"), (3, "sig")),
    "macd_hist": ((1, "f"), (2, "s"), (3, "sig")),
    "bb_upper": ((1, "n"),),
    "bb_mid": ((1, "n"),),
    "bb_lower": ((1, "n"),),
    "atr": ((0, "n"),),
    "std": ((1, "n"),),
    "highest": ((1, "n"),),
    "lowest": ((1, "n"),),
    "sum": ((1, "n"),),
    "mean": ((1, "n"),),
    "shift": ((1, "n"),),
    "change": ((1, "n"),),
    "pct_change": ((1, "n"),),
    "zscore": ((1, "n"),),
    "normalize": ((1, "n"),),
    "rank": ((1, "n"),),
    "vwap": ((0, "n"),),
}


# ── 안전 파서 ─────────────────────────────────────────────────────────────

_ALLOWED_NODES = (
    ast.Expression,
    ast.BinOp,
    ast.UnaryOp,
    ast.BoolOp,
    ast.Compare,
    ast.Call,
    ast.Name,
    ast.Constant,
    ast.Load,
    ast.Add,
    ast.Sub,
    ast.Mult,
    ast.Div,
    ast.Pow,
    ast.Mod,
    ast.USub,
    ast.UAdd,
    ast.Not,
    ast.And,
    ast.Or,
    ast.Lt,
    ast.LtE,
    ast.Gt,
    ast.GtE,
    ast.Eq,
    ast.NotEq,
    ast.BitAnd,
    ast.BitOr,
    ast.Invert,
    ast.keyword,
)


def period_arg(node: ast.Call, pos: int, name: str) -> ast.AST | None:
    """호출 노드에서 기간 인자(위치 또는 키워드)를 찾는다."""
    if len(node.args) > pos:
        return node.args[pos]
    for kw in node.keywords:
        if kw.arg == name:
            return kw.value
    return None


def _static_value(node: ast.AST, params: dict[str, float] | None) -> float | None:
    """상수·params·사칙연산만으로 된 식이면 값을 계산한다(시리즈가 끼면 None)."""
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
        return float(node.value)
    if isinstance(node, ast.Name):
        if params is not None and node.id in params:
            return float(params[node.id])
        return math.pi if node.id == "pi" else None
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
        v = _static_value(node.operand, params)
        return None if v is None else (-v if isinstance(node.op, ast.USub) else v)
    if isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Add, ast.Sub, ast.Mult, ast.Div)):
        a, b = _static_value(node.left, params), _static_value(node.right, params)
        if a is None or b is None:
            return None
        if isinstance(node.op, ast.Add):
            return a + b
        if isinstance(node.op, ast.Sub):
            return a - b
        if isinstance(node.op, ast.Mult):
            return a * b
        return a / b if b != 0 else None
    return None


def _check_shift(node: ast.Call, params: dict[str, float] | None) -> None:
    arg = period_arg(node, 1, "n")
    if arg is None:
        return  # 기본값 1
    neg = isinstance(arg, ast.UnaryOp) and isinstance(arg.op, ast.USub)
    value = _static_value(arg, params)
    if neg or (value is not None and value < 1):
        raise FormulaError("shift() 의 기간은 1 이상이어야 합니다 — 미래 봉 참조(look-ahead)는 허용되지 않습니다.")


def parse_expr(expr: str, params: dict[str, float] | None = None) -> ast.Expression:
    """문법·구문 검사. params 를 주면 shift 기간에 쓰인 파라미터 값까지 확인한다."""
    if not isinstance(expr, str) or not expr.strip():
        raise FormulaError("산식이 비어 있습니다.")
    if len(expr) > MAX_EXPR_LEN:
        raise FormulaError(f"산식이 너무 깁니다 ({MAX_EXPR_LEN}자 초과).")
    try:
        tree = ast.parse(expr.strip(), mode="eval")
    except SyntaxError as exc:
        raise FormulaError(f"문법 오류: {exc.msg} (위치 {exc.offset})") from None
    count = 0
    for node in ast.walk(tree):
        count += 1
        if not isinstance(node, _ALLOWED_NODES):
            raise FormulaError(f"허용되지 않는 구문입니다: {type(node).__name__}")
        if isinstance(node, ast.Constant) and not isinstance(node.value, (int, float, bool)):
            raise FormulaError("숫자 상수만 사용할 수 있습니다.")
        if isinstance(node, ast.Call) and not isinstance(node.func, ast.Name):
            raise FormulaError("함수는 이름으로만 호출할 수 있습니다 (속성 접근 불가).")
        if isinstance(node, ast.keyword) and node.arg is None:
            raise FormulaError("**kwargs 형태의 인자는 쓸 수 없습니다.")
        if isinstance(node, ast.Name) and node.id.startswith("_"):
            raise FormulaError("밑줄로 시작하는 이름은 사용할 수 없습니다.")
        if isinstance(node, ast.Name) and node.id in RESERVED_FUTURE:
            raise FormulaError(f"{node.id} 는 예약어입니다(ML 점수 변수는 2차 확장점, 아직 사용할 수 없음).")
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "shift":
            _check_shift(node, params)
    if count > MAX_NODES:
        raise FormulaError(f"산식이 너무 복잡합니다 (노드 {count}개 > {MAX_NODES}).")
    return tree


def referenced_names(expr: str) -> tuple[set[str], set[str]]:
    """(변수 이름, 함수 이름)."""
    tree = parse_expr(expr)
    funcs = {n.func.id for n in ast.walk(tree) if isinstance(n, ast.Call)}
    names = {n.id for n in ast.walk(tree) if isinstance(n, ast.Name)} - funcs
    return names, funcs


# ── 평가기 ────────────────────────────────────────────────────────────────


class Evaluator:
    """한 종목 OHLCV 표(열: open·high·low·close·volume, 시간순) 위에서 산식을 계산한다."""

    def __init__(self, df: pd.DataFrame, params: dict[str, float] | None = None):
        missing = [c for c in SERIES_VARS if c not in df.columns]
        if missing:
            raise FormulaError(f"시세 열이 없습니다: {missing}")
        self.df = df
        self.params = {k: float(v) for k, v in (params or {}).items()}
        self.close = df["close"].astype(float)
        self.funcs = make_functions(df)
        self.vars: dict[str, Any] = {c: df[c].astype(float) for c in SERIES_VARS}
        for k, v in self.params.items():
            if k in RESERVED_NAMES:
                raise FormulaError(f"파라미터 이름 '{k}' 은 예약어와 겹칩니다.")
            self.vars[k] = v
        self.vars.update({"True": True, "False": False, "pi": math.pi})

    def eval(self, expr: str | ast.Expression):
        tree = parse_expr(expr, self.params) if isinstance(expr, str) else expr
        return self._ev(tree.body)

    def series(self, expr: str) -> pd.Series:
        """숫자 시리즈(스칼라 결과는 브로드캐스트)."""
        out = self.eval(expr)
        return pd.to_numeric(_s(out, self.close), errors="coerce").astype("float64")

    def condition(self, expr: str) -> pd.Series:
        """bool 시리즈. 계산 불가(NaN)는 False."""
        return _b(self.eval(expr), self.close)

    def _ev(self, node):  # noqa: C901 — 노드 종류별 분기
        if isinstance(node, ast.Constant):
            return node.value
        if isinstance(node, ast.Name):
            if node.id not in self.vars:
                raise FormulaError(
                    f"알 수 없는 이름: {node.id} (사용 가능: open/high/low/close/volume, params 키, 함수 목록 참고)"
                )
            return self.vars[node.id]
        if isinstance(node, ast.UnaryOp):
            v = self._ev(node.operand)
            if isinstance(node.op, ast.USub):
                return -v
            if isinstance(node.op, ast.UAdd):
                return v
            return ~_b(v, self.close) if isinstance(v, pd.Series) else (not v)
        if isinstance(node, ast.BinOp):
            a, b = self._ev(node.left), self._ev(node.right)
            op = node.op
            if isinstance(op, ast.Add):
                return a + b
            if isinstance(op, ast.Sub):
                return a - b
            if isinstance(op, ast.Mult):
                return a * b
            if isinstance(op, ast.Div):
                bb = _s(b, self.close).replace(0, np.nan) if isinstance(b, pd.Series) else (b if b != 0 else np.nan)
                return a / bb
            if isinstance(op, ast.Mod):
                return a % b
            if isinstance(op, ast.Pow):
                if isinstance(b, pd.Series) or not isinstance(b, (int, float)) or abs(b) > 10:
                    raise FormulaError("거듭제곱 지수는 |n| ≤ 10 인 숫자여야 합니다.")
                return _s(a, self.close) ** b if isinstance(a, pd.Series) else a**b
            if isinstance(op, ast.BitAnd):
                return _b(a, self.close) & _b(b, self.close)
            if isinstance(op, ast.BitOr):
                return _b(a, self.close) | _b(b, self.close)
        if isinstance(node, ast.BoolOp):
            vals = [self._ev(v) for v in node.values]
            if not any(isinstance(v, pd.Series) for v in vals):
                out = bool(vals[0])
                for v in vals[1:]:
                    out = (out and bool(v)) if isinstance(node.op, ast.And) else (out or bool(v))
                return out
            out = _b(vals[0], self.close)
            for v in vals[1:]:
                out = (out & _b(v, self.close)) if isinstance(node.op, ast.And) else (out | _b(v, self.close))
            return out
        if isinstance(node, ast.Compare):
            left = self._ev(node.left)
            result = None
            for op, comp in zip(node.ops, node.comparators, strict=True):
                right = self._ev(comp)
                if isinstance(op, ast.Lt):
                    r = left < right
                elif isinstance(op, ast.LtE):
                    r = left <= right
                elif isinstance(op, ast.Gt):
                    r = left > right
                elif isinstance(op, ast.GtE):
                    r = left >= right
                elif isinstance(op, ast.Eq):
                    r = left == right
                else:
                    r = left != right
                result = r if result is None else (_b(result, self.close) & _b(r, self.close))
                left = right
            return result
        if isinstance(node, ast.Call):
            name = node.func.id
            if name not in self.funcs:
                raise FormulaError(f"알 수 없는 함수: {name}")
            args = [self._ev(a) for a in node.args]
            kwargs = {k.arg: self._ev(k.value) for k in node.keywords}
            try:
                return self.funcs[name](*args, **kwargs)
            except TypeError as exc:
                raise FormulaError(f"{name}: 인자 오류 ({exc})") from None
        raise FormulaError(f"지원하지 않는 구문: {type(node).__name__}")


# ── 정의 검사·checksum ────────────────────────────────────────────────────


def check_params(params: dict | None) -> dict[str, float]:
    out: dict[str, float] = {}
    for k, v in (params or {}).items():
        if not isinstance(k, str) or not k.isidentifier() or k.startswith("_"):
            raise FormulaError(f"파라미터 이름이 올바르지 않습니다: {k}")
        if k in RESERVED_NAMES:
            raise FormulaError(f"파라미터 이름 '{k}' 은 예약어(시리즈/함수/예약 변수 이름)와 겹칩니다.")
        if isinstance(v, bool):
            raise FormulaError(f"파라미터 {k} 값은 숫자여야 합니다.")
        try:
            fv = float(v)
        except (TypeError, ValueError):
            raise FormulaError(f"파라미터 {k} 값은 숫자여야 합니다.") from None
        if not math.isfinite(fv):
            raise FormulaError(f"파라미터 {k} 값이 유한한 숫자가 아닙니다.")
        out[k] = fv
    return out


def definition_checksum(exprs: dict[str, str | None], params: dict | None) -> str:
    payload = json.dumps(
        {
            "e": {k: (v or "").strip() for k, v in sorted(exprs.items())},
            "p": {k: float(v) for k, v in sorted((params or {}).items())},
        },
        sort_keys=True,
        ensure_ascii=False,
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


def validate_definition(exprs: dict[str, str | None], params: dict | None = None, required=("entry", "exit")) -> dict:
    """데이터 없이 문법·이름·기간 인자 검사. exprs = {"entry": ..., "exit": ..., "indicator": ...}.

    반환: 사용 변수/함수, checksum. 잘못되면 FormulaError(어느 산식인지 표시).
    """
    p = check_params(params)
    used_vars: set[str] = set()
    used_funcs: set[str] = set()
    for label, expr in exprs.items():
        if not expr or not str(expr).strip():
            if label in required:
                raise FormulaError(f"{label} 산식은 필수입니다.")
            continue
        try:
            names, fs = referenced_names(expr)
            parse_expr(expr, p)  # params 값까지 넣은 shift 검사
        except FormulaError as exc:
            raise FormulaError(f"{label}: {exc}") from None
        unknown_f = fs - set(FUNCTION_NAMES)
        if unknown_f:
            raise FormulaError(f"{label}: 알 수 없는 함수 {sorted(unknown_f)}")
        unknown_v = names - set(SERIES_VARS) - set(p) - set(CONSTANTS)
        if unknown_v:
            raise FormulaError(
                f"{label}: 알 수 없는 이름 {sorted(unknown_v)} — params 에 정의하거나 오타를 확인하세요."
            )
        _check_periods(label, expr, p)
        used_vars |= names
        used_funcs |= fs
    return {
        "ok": True,
        "variables": sorted(used_vars),
        "functions": sorted(used_funcs),
        "checksum": definition_checksum(exprs, p),
    }


def _check_periods(label: str, expr: str, params: dict[str, float]) -> None:
    """기간 인자가 상수·params 로 정해지면 범위(1~500, 정수)를 미리 확인한다(실행 전 오류)."""
    for node in ast.walk(parse_expr(expr, params)):
        if not (isinstance(node, ast.Call) and isinstance(node.func, ast.Name)):
            continue
        for pos, name in PERIOD_ARGS.get(node.func.id, ()):
            arg = period_arg(node, pos, name)
            value = None if arg is None else _static_value(arg, params)
            if value is not None:
                try:
                    _n(value, node.func.id, 1)
                except FormulaError as exc:
                    raise FormulaError(f"{label}: {exc}") from None


# 기간 인자를 생략했을 때 함수가 쓰는 기본 lookback(make_functions 기본값). macd 는 slow + signal.
_DEFAULT_LOOKBACK = {
    "rsi": 14,
    "macd": 35,
    "macd_signal": 35,
    "macd_hist": 35,
    "bb_upper": 20,
    "bb_mid": 20,
    "bb_lower": 20,
    "atr": 14,
    "shift": 1,
    "change": 1,
    "pct_change": 1,
    "zscore": 20,
    "normalize": 20,
    "rank": 20,
    "vwap": 20,
    "crossover": 1,
    "crossunder": 1,
}


def lookback_bars(expr: str, params: dict | None = None) -> int:
    """산식이 참조하는 과거 봉 수의 상한. 중첩 호출은 안쪽 lookback 을 더한다(sma(shift(x,1),20) → 21).

    기간이 시리즈 식이라 정적으로 알 수 없으면 상한 MAX_PERIOD 로 본다. ema/rsi 류의 지수 평활은 이론상 전체
    이력에 의존하므로 기간 × 3 을 쓴다(워밍업 결과 차이 < 5% 수준).
    """
    p = {k: float(v) for k, v in (params or {}).items()}

    def walk(node) -> int:
        if isinstance(node, ast.Expression):
            return walk(node.body)
        children = [c for c in ast.iter_child_nodes(node) if not isinstance(c, (ast.Load, ast.operator, ast.cmpop))]
        inner = max((walk(c) for c in children), default=0)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            name = node.func.id
            own = 0
            for pos, arg_name in PERIOD_ARGS.get(name, ()):
                arg = period_arg(node, pos, arg_name)
                if arg is None:
                    continue
                v = _static_value(arg, p)
                own = max(own, MAX_PERIOD if v is None else int(v))
            if name.startswith("macd"):
                own = max(own, 35) if own == 0 else own + 9
            own = own or _DEFAULT_LOOKBACK.get(name, 0)
            if name in ("ema", "rsi", "atr", "macd", "macd_signal", "macd_hist"):
                own *= 3
            return inner + own
        return inner

    return walk(parse_expr(expr, p))


def frame_from_panel(panel, symbol: str) -> pd.DataFrame:
    """PricePanel 의 한 종목 → OHLCV 표. 종가가 없는 날(상장 전 등)은 뺀다(추정 채움 없음)."""
    df = pd.DataFrame({f: getattr(panel, f)[symbol] for f in SERIES_VARS})
    return df[df["close"].notna()]
