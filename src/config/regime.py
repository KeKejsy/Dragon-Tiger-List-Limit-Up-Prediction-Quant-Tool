"""A 股涨跌幅制度规则。

所有制度断点集中在这里，不要散落在业务代码里。
每个断点都要有出处，改动前先核对交易所规则原文。
"""
from datetime import date
from decimal import Decimal

# ---- 制度断点 ----
# 主板 ST/*ST 涨跌幅由 5% 放宽至 10%
# 依据：沪深交易所《交易规则(2026年修订)》，2026-07-06 起施行
ST_MAIN_BOARD_10PCT_FROM = date(2026, 7, 6)

# 创业板涨跌幅由 10% 放开至 20%（注册制首批）
# 依据：深交所 2020-08-24 创业板注册制首批上市
CHINEXT_20PCT_FROM = date(2020, 8, 24)


def classify_board(code: str) -> str:
    """按 6 位代码判断板块。只做代码层面判断，不含上市日期。"""
    code = str(code).zfill(6)
    if code.startswith(("600", "601", "603", "605")):
        return "sh_main"
    if code.startswith(("000", "001", "002")):
        return "sz_main"
    if code.startswith("300") or code.startswith("301"):
        return "chinext"
    if code.startswith("688") or code.startswith("689"):
        return "star"
    if code.startswith(("8", "4", "9")):
        return "bse"
    return "unknown"


def is_main_board(code: str) -> bool:
    return classify_board(code) in ("sh_main", "sz_main")


def limit_ratio(code: str, is_st: bool, trade_date: date) -> Decimal | None:
    """返回当日涨跌幅比例。返回 None 表示当日无涨跌幅限制（新股特殊期）。"""
    board = classify_board(code)

    if board in ("sh_main", "sz_main"):
        if is_st:
            # 2026-07-06 前 5%，之后与普通股一致 10%
            return Decimal("0.10") if trade_date >= ST_MAIN_BOARD_10PCT_FROM else Decimal("0.05")
        return Decimal("0.10")

    if board == "chinext":
        # 2020-08-24 之前创业板是 10%
        return Decimal("0.20") if trade_date >= CHINEXT_20PCT_FROM else Decimal("0.10")

    if board == "star":
        return Decimal("0.20")

    if board == "bse":
        return Decimal("0.30")

    return None
