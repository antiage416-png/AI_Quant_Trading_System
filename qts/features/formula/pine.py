# 출처: lumina-invest app/services/formula.py @ 3459717 (to_pine, _PINE_SPEC, _pine_expr, _pine_is_bool, _pine_hist 등)
# 변경:
#   - std/bb_*/zscore 의 ta.stdev 에 biased=false 를 명시 — 원본은 "ta.stdev(표본)"이라 적었지만 Pine 기본값은
#     모표준편차(biased=true)라 DSL(pandas ddof=1)과 값이 달랐다.
#   - 전략 스펙(entry/exit/indicator) 입력, 상태 신호(진입 후 보유, 청산 우선)를 plot 으로 함께 내보냄.
#   - 길이 파라미터 판정은 core.PERIOD_ARGS 를 공유.
"""DSL → Pine Script v6 (PRD F-S4, TradingView 교차 확인용).

변환할 수 없는 함수·구문은 깨진 코드를 내보내지 않고 FormulaError 로 알린다.
Pine 의 함정: 거듭제곱 연산자가 없어 math.pow, ta.obv 는 내장 변수, 참·거짓은 소문자,
v6 는 숫자→bool 암묵 변환이 없어 신호 자리에 bool() 캐스팅, 길이 인자는 series int.
"""

from __future__ import annotations

import ast
import re
from typing import Any

from .core import PERIOD_ARGS, FormulaError, parse_expr, period_arg


def _len(a: str) -> str:
    """기간 인자. 식(n*2 …)은 int() 로 감싼다 — v6 는 정수끼리 나눠도 실수다."""
    return a if re.fullmatch(r"[A-Za-z_]\w*|\d+", a.strip()) else f"int({a})"


def _hist(x: str, n: str) -> str:
    """Pine 과거 참조 연산자. 같은 값에 두 번 쓸 수 없다(close[1][2] 는 오류)."""
    if x.rstrip().endswith("]"):
        raise FormulaError(
            "shift()/pct_change() 를 중첩할 수 없습니다 — Pine 은 같은 값에 과거 참조([]) 를 "
            "한 번만 허용합니다. shift(close, 3) 처럼 기간을 합쳐 쓰세요."
        )
    return f"({x})[{n}]"


def _stdev(x: str, n: str) -> str:
    return f"ta.stdev({x}, {_len(n)}, false)"


def _macd_line(x, f, s):
    return f"(ta.ema({x}, {_len(f)}) - ta.ema({x}, {_len(s)}))"


SPEC: dict[str, Any] = {
    "sma": lambda x, n: f"ta.sma({x}, {_len(n)})",
    "ema": lambda x, n: f"ta.ema({x}, {_len(n)})",
    "rsi": lambda x, n="14": f"ta.rsi({x}, {_len(n)})",
    "macd": lambda x, f="12", s="26", sig="9": _macd_line(x, f, s),
    "macd_signal": lambda x, f="12", s="26", sig="9": f"ta.ema({_macd_line(x, f, s)}, {_len(sig)})",
    "macd_hist": lambda x, f="12", s="26", sig="9": (
        f"({_macd_line(x, f, s)} - ta.ema({_macd_line(x, f, s)}, {_len(sig)}))"
    ),
    "bb_upper": lambda x, n="20", k="2.0": f"(ta.sma({x}, {_len(n)}) + {k} * {_stdev(x, n)})",
    "bb_mid": lambda x, n="20", k="2.0": f"ta.sma({x}, {_len(n)})",
    "bb_lower": lambda x, n="20", k="2.0": f"(ta.sma({x}, {_len(n)}) - {k} * {_stdev(x, n)})",
    "atr": lambda n="14": f"ta.atr({_len(n)})",
    "std": lambda x, n: _stdev(x, n),
    "highest": lambda x, n: f"ta.highest({x}, {_len(n)})",
    "lowest": lambda x, n: f"ta.lowest({x}, {_len(n)})",
    "sum": lambda x, n: f"math.sum({x}, {_len(n)})",
    "mean": lambda x, n: f"ta.sma({x}, {_len(n)})",
    "shift": lambda x, n="1": _hist(x, _len(n)),
    "change": lambda x, n="1": f"ta.change({x}, {_len(n)})",
    "pct_change": lambda x, n="1": f"(({x}) / {_hist(x, _len(n))} - 1)",
    "zscore": lambda x, n="20": f"(({x} - ta.sma({x}, {_len(n)})) / {_stdev(x, n)})",
    "normalize": lambda x, n="20": (
        f"(({x} - ta.lowest({x}, {_len(n)})) / (ta.highest({x}, {_len(n)}) - ta.lowest({x}, {_len(n)})))"
    ),
    "rank": lambda x, n="20": f"(ta.percentrank({x}, {_len(n)}) / 100)",
    "crossover": lambda a, b: f"ta.crossover({a}, {b})",
    "crossunder": lambda a, b: f"ta.crossunder({a}, {b})",
    "where": lambda cond, a, b: f"({cond} ? {a} : {b})",
    "abs": lambda x: f"math.abs({x})",
    "log": lambda x: f"math.log({x})",
    "sqrt": lambda x: f"math.sqrt({x})",
    "sign": lambda x: f"math.sign({x})",
    "clip": lambda x, lo_, hi_: f"math.min(math.max({x}, {lo_}), {hi_})",
    "max": lambda a, b: f"math.max({a}, {b})",
    "min": lambda a, b: f"math.min({a}, {b})",
    "nz": lambda x, v="0.0": f"nz({x}, {v})",
    "typical": lambda: "hlc3",
    "vwap": lambda n="20": f"(math.sum(hlc3 * volume, {_len(n)}) / math.sum(volume, {_len(n)}))",
    "obv": lambda: "ta.obv",
    "barssince": lambda cond: f"ta.barssince({cond})",
}

_BINOPS = {ast.Add: "+", ast.Sub: "-", ast.Mult: "*", ast.Div: "/", ast.Mod: "%"}
_CMPOPS = {ast.Lt: "<", ast.LtE: "<=", ast.Gt: ">", ast.GtE: ">=", ast.Eq: "==", ast.NotEq: "!="}
_BOOL_FUNCS = ("crossover", "crossunder")


def is_bool(node: ast.AST) -> bool:
    """이 노드가 Pine 에서 bool 로 평가되는지."""
    if isinstance(node, ast.Expression):
        return is_bool(node.body)
    if isinstance(node, (ast.Compare, ast.BoolOp)):
        return True
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.Not, ast.Invert)):
        return True
    if isinstance(node, ast.BinOp) and isinstance(node.op, (ast.BitAnd, ast.BitOr)):
        return True
    if isinstance(node, ast.Constant) and isinstance(node.value, bool):
        return True
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
        return node.func.id in _BOOL_FUNCS
    return False


def expr_to_pine(node: ast.AST) -> str:
    """검증된 DSL AST → Pine Script v6 식 문자열."""
    if isinstance(node, ast.Expression):
        return expr_to_pine(node.body)
    if isinstance(node, ast.Constant):
        if isinstance(node.value, bool):
            return "true" if node.value else "false"
        return repr(node.value)
    if isinstance(node, ast.Name):
        return {"pi": "math.pi", "True": "true", "False": "false"}.get(node.id, node.id)
    if isinstance(node, ast.BinOp):
        left, right = expr_to_pine(node.left), expr_to_pine(node.right)
        if isinstance(node.op, ast.Pow):
            return f"math.pow({left}, {right})"
        if isinstance(node.op, (ast.BitAnd, ast.BitOr)):
            return f"({left} {'and' if isinstance(node.op, ast.BitAnd) else 'or'} {right})"
        op = _BINOPS.get(type(node.op))
        if op is None:
            raise FormulaError(f"Pine 으로 변환할 수 없는 연산자입니다: {type(node.op).__name__}")
        return f"({left} {op} {right})"
    if isinstance(node, ast.UnaryOp):
        operand = expr_to_pine(node.operand)
        if isinstance(node.op, (ast.Not, ast.Invert)):
            return f"(not {operand})"
        return f"({'-' if isinstance(node.op, ast.USub) else '+'}{operand})"
    if isinstance(node, ast.BoolOp):
        op = "and" if isinstance(node.op, ast.And) else "or"
        return "(" + f" {op} ".join(expr_to_pine(v) for v in node.values) + ")"
    if isinstance(node, ast.Compare):
        parts, left = [], node.left
        for op, right in zip(node.ops, node.comparators, strict=True):
            sym = _CMPOPS.get(type(op))
            if sym is None:
                raise FormulaError(f"Pine 으로 변환할 수 없는 비교 연산자입니다: {type(op).__name__}")
            parts.append(f"({expr_to_pine(left)} {sym} {expr_to_pine(right)})")
            left = right
        return parts[0] if len(parts) == 1 else "(" + " and ".join(parts) + ")"
    if isinstance(node, ast.Call):
        name = node.func.id
        fn = SPEC.get(name)
        if fn is None:
            raise FormulaError(f"Pine 으로 변환할 수 없는 함수입니다: {name}()")
        try:
            return fn(*[expr_to_pine(a) for a in node.args], **{k.arg: expr_to_pine(k.value) for k in node.keywords})
        except TypeError as exc:
            raise FormulaError(f"{name}(): Pine 변환 인자가 맞지 않습니다 ({exc}).") from None
    raise FormulaError(f"Pine 으로 변환할 수 없는 구문입니다: {type(node).__name__}")


def length_params(*exprs: str | None) -> set[str]:
    """기간 자리에 직접 쓰인 파라미터 이름 → input.int. 나머지(배수 k 등)는 input.float."""
    out: set[str] = set()
    for e in exprs:
        if not e or not str(e).strip():
            continue
        for node in ast.walk(parse_expr(e)):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
                for pos, name in PERIOD_ARGS.get(node.func.id, ()):
                    arg = period_arg(node, pos, name)
                    if isinstance(arg, ast.Name):
                        out.add(arg.id)
    return out


def _expr(e: str, as_bool: bool = False) -> str:
    tree = parse_expr(e)
    out = expr_to_pine(tree)
    return f"bool({out})" if as_bool and not is_bool(tree) else out


def to_pine(
    name: str,
    indicator_expr: str | None,
    buy_expr: str | None,
    sell_expr: str | None,
    params: dict | None,
    *,
    header: list[str] | None = None,
) -> str:
    """DSL → Pine Script v6 indicator. buy/sell 이 있으면 상태 신호(청산 우선)도 함께 그린다."""
    title = str(name).replace("\\", "").replace('"', "'") or "qts indicator"
    lines = [
        "//@version=6",
        f'indicator("{title}", overlay=false)',
        "// qts formula DSL 에서 자동 생성 (Pine Script v6).",
        "// 근사한 부분: rank() 는 ta.percentrank/100(<= 기준), vwap(n) 은 hlc3·거래량의 n봉 롤링 가중평균,",
        "//            ema/macd 는 Pine 이 첫 값을 SMA 로 시작해 앞부분 워밍업 구간 값이 조금 다를 수 있습니다.",
        *(f"// {h}" for h in (header or [])),
    ]
    lp = length_params(indicator_expr, buy_expr, sell_expr)
    for k, v in (params or {}).items():
        fv = float(v)
        lines.append(f'{k} = input.int({int(round(fv))}, "{k}")' if k in lp else f'{k} = input.float({fv}, "{k}")')
    if indicator_expr and str(indicator_expr).strip():
        lines.append(f"ind = {_expr(indicator_expr)}")
        lines.append('plot(ind, title="indicator", color=color.blue)')
    if buy_expr and str(buy_expr).strip():
        lines.append(f"buy_signal  = {_expr(buy_expr, as_bool=True)}")
        lines.append(
            'plotshape(buy_signal, title="buy", style=shape.triangleup, location=location.bottom, color=color.green)'
        )
    if sell_expr and str(sell_expr).strip():
        lines.append(f"sell_signal = {_expr(sell_expr, as_bool=True)}")
        lines.append(
            'plotshape(sell_signal, title="sell", style=shape.triangledown, location=location.top, color=color.red)'
        )
    if buy_expr and sell_expr and str(buy_expr).strip() and str(sell_expr).strip():
        lines += [
            "// 상태 신호: 진입 조건이면 보유 시작, 청산 조건이면 해제. 둘 다 참이면 청산 우선(qts 규칙).",
            "var int state = 0",
            "state := sell_signal ? 0 : buy_signal ? 1 : state",
            'plot(state, title="state", color=color.orange, display=display.data_window)',
        ]
    return "\n".join(lines) + "\n"
