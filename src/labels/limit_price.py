"""涨停价 / 跌停价计算。

三个必须踩对的点：
1. 四舍五入用 ROUND_HALF_UP，不能用 Python 内置 round（银行家舍入）
   例：8.35 * 1.1 = 9.185 → 正确 9.19，round() 会给 9.18
2. 基准是「前收盘价」，不是当日开盘价/收盘价
3. 判断是否涨停要给容差（0.005 = 半个最小变动单位），
   否则 baostock 的浮点误差会导致 9.185 记成 9.184999 判不出来
"""
from datetime import date
from decimal import Decimal, ROUND_HALF_UP

from src.config.regime import limit_ratio

TOL = 0.005  # 半个最小变动单位


def _round_to_cent(value: Decimal) -> float:
    return float(value.quantize(Decimal("0.01"), rounding=ROUND_HALF_UP))


def limit_price(preclose: float, code: str, is_st: bool, trade_date: date) -> float | None:
    """涨停价。返回 None 表示当日无涨跌幅限制。"""
    ratio = limit_ratio(code, is_st, trade_date)
    if ratio is None:
        return None
    return _round_to_cent(Decimal(str(preclose)) * (Decimal("1") + ratio))


def floor_price(preclose: float, code: str, is_st: bool, trade_date: date) -> float | None:
    """跌停价。"""
    ratio = limit_ratio(code, is_st, trade_date)
    if ratio is None:
        return None
    return _round_to_cent(Decimal(str(preclose)) * (Decimal("1") - ratio))


def is_limit_up(close: float, lp: float | None) -> bool:
    if lp is None:
        return False
    return close >= lp - TOL


def is_limit_down(close: float, fp: float | None) -> bool:
    if fp is None:
        return False
    return close <= fp + TOL
