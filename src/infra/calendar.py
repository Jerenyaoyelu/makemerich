from __future__ import annotations

from datetime import datetime
import re


def normalize_code(code: str | int) -> str:
    s = re.sub(r"\D", "", str(code).strip())
    return s.zfill(6)


def detect_board(code: str) -> str:
    """Return canonical board: sh_main / sz_main / gem / star / bj."""
    c = normalize_code(code)
    if c.startswith(("688", "689")):
        return "star"
    if c.startswith(("300", "301")):
        return "gem"
    if c.startswith(("8", "4", "92")):
        return "bj"
    if c.startswith(("600", "601", "603", "605")):
        return "sh_main"
    return "sz_main"


def is_main_board(board: str) -> bool:
    return board in ("sh_main", "sz_main")


def limit_pct_threshold(board: str, is_st: bool = False) -> float:
    """Return statutory daily limit ratio (e.g. 0.10, 0.20, 0.30, 0.05)."""
    if board == "bj":
        return 0.30
    if board in ("gem", "star"):
        return 0.20
    if is_st:
        return 0.05
    return 0.10


def limit_up_price(pre_close: float, board: str, is_st: bool = False) -> float:
    """Exact A-share rounded limit-up price (2 decimal places)."""
    ratio = limit_pct_threshold(board, is_st)
    return round(pre_close * (1.0 + ratio) + 1e-8, 2)


def limit_down_price(pre_close: float, board: str, is_st: bool = False) -> float:
    ratio = limit_pct_threshold(board, is_st)
    return round(pre_close * (1.0 - ratio) + 1e-8, 2)


def em_secid(code: str) -> str:
    """Convert 6-digit code to Eastmoney secid: 1.6xxxxx / 0.0/3/8/9xxxxx."""
    c = normalize_code(code)
    mkt = "1" if c.startswith(("6", "900")) else "0"
    return f"{mkt}.{c}"


def sina_symbol(code: str) -> str:
    c = normalize_code(code)
    if c.startswith(("6", "900")):
        return f"sh{c}"
    if c.startswith(("8", "4", "92")):
        return f"bj{c}"
    return f"sz{c}"


def map_publish_ts_to_trade_date(
    publish_ts: str, trading_dates: list[str]
) -> str | None:
    """Strict PIT mapping: announcements <= 09:25:00 take effect that trading day; else next trading day."""
    if not trading_dates:
        return None
    ts_str = str(publish_ts).strip()
    if len(ts_str) == 10:
        # Date-only announcements conservatively take effect next trading day after close
        ts_str = ts_str + " 18:00:00"
    try:
        dt = datetime.strptime(ts_str[:19], "%Y-%m-%d %H:%M:%S")
    except ValueError:
        return None

    date_str = dt.strftime("%Y-%m-%d")
    time_str = dt.strftime("%H:%M:%S")
    # Find first trading date >= date_str
    import bisect

    idx = bisect.bisect_left(trading_dates, date_str)
    if idx >= len(trading_dates):
        return None
    if trading_dates[idx] == date_str:
        if time_str <= "09:25:00":
            return trading_dates[idx]
        return trading_dates[idx + 1] if idx + 1 < len(trading_dates) else None
    # Published on weekend/holiday -> takes effect on next trading day
    return trading_dates[idx]


def statutory_holder_effective_date(end_date: str, notice_date: str | None) -> str:
    """Strict PIT effective date for Top-10 freeholders.
    Uses actual disclosure date (notice_date) when valid; otherwise conservative statutory deadline.
    """
    if notice_date and str(notice_date).strip() not in ("", "None", "NaT", "nan"):
        nd = str(notice_date).strip()[:10]
        if len(nd) == 10 and nd >= str(end_date)[:10]:
            return nd
    ed = str(end_date)[:10]
    yr = int(ed[:4])
    md = ed[5:10]
    if md == "03-31":
        return f"{yr}-05-01"
    if md == "06-30":
        return f"{yr}-09-01"
    if md == "09-30":
        return f"{yr}-11-01"
    # Annual report 12-31 -> April 30 deadline
    return f"{yr + 1}-05-01"
