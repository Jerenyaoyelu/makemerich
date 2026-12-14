from __future__ import annotations

import re
import time
from typing import Any

import pandas as pd

from src.infra.calendar import em_secid, normalize_code, sina_symbol
from src.infra.http_client import build_session
from src.infra.logger import get_logger

log = get_logger("collectors.auction_quote")


def _fetch_tencent_batch(codes: list[str], timeout: float = 2.5) -> pd.DataFrame:
    syms = [sina_symbol(c) for c in codes]
    url = "http://qt.gtimg.cn/q=" + ",".join(syms)
    s = build_session()
    resp = s.get(url, timeout=timeout)
    resp.raise_for_status()
    resp.encoding = "gbk"

    rows = []
    for line in resp.text.strip().splitlines():
        m = re.match(r'^v_\w+="(.+)";?$', line.strip())
        if not m:
            continue
        f = m.group(1).split("~")
        if len(f) < 38:
            continue
        code = normalize_code(f[2])
        name = f[1].strip()
        price = float(f[3] or 0.0)
        pre_close = float(f[4] or 0.0)
        open_px = float(f[5] or 0.0)
        vol_hand = float(f[6] or 0.0)
        high_px = float(f[33] or 0.0) if len(f) > 33 else 0.0
        low_px = float(f[34] or 0.0) if len(f) > 34 else 0.0
        amount_wan = float(f[37] or 0.0)  # 万元
        vwap = round((amount_wan * 100.0) / vol_hand, 3) if vol_hand > 0 and amount_wan > 0 else 0.0
        # Fallback if auction just finished and price == 0
        eff_open = open_px if open_px > 0 else price
        open_pct = ((eff_open / pre_close - 1.0) * 100.0) if pre_close > 0 and eff_open > 0 else float("nan")
        rows.append(
            {
                "code": code,
                "name": name,
                "pre_close": pre_close,
                "open_px": eff_open,
                "last_px": price,
                "high_px": high_px if high_px > 0 else price,
                "low_px": low_px if low_px > 0 else price,
                "vwap": vwap if vwap > 0 else price,
                "open_pct": round(open_pct, 2),
                "vol_hand": vol_hand,
                "auc_amt_yi": round(amount_wan / 10000.0, 4),
                "bid1_px": float(f[9] or 0.0),
                "bid1_vol": float(f[10] or 0.0),
                "ask1_px": float(f[19] or 0.0),
                "ask1_vol": float(f[20] or 0.0),
                "source": "tencent",
            }
        )
    return pd.DataFrame(rows)


def _fetch_sina_batch(codes: list[str], timeout: float = 2.5) -> pd.DataFrame:
    syms = [sina_symbol(c) for c in codes]
    url = "http://hq.sinajs.cn/list=" + ",".join(syms)
    s = build_session({"Referer": "https://finance.sina.com.cn"})
    resp = s.get(url, timeout=timeout)
    resp.raise_for_status()
    resp.encoding = "gbk"

    rows = []
    for line in resp.text.strip().splitlines():
        m = re.match(r'^var hq_str_(?:sh|sz|bj)(\d{6})="(.*)";?$', line.strip())
        if not m or not m.group(2):
            continue
        code = normalize_code(m.group(1))
        f = m.group(2).split(",")
        if len(f) < 12:
            continue
        name = f[0].strip()
        open_px = float(f[1] or 0.0)
        pre_close = float(f[2] or 0.0)
        last_px = float(f[3] or 0.0)
        high_px = float(f[4] or 0.0)
        low_px = float(f[5] or 0.0)
        vol_shares = float(f[8] or 0.0)
        amt_yuan = float(f[9] or 0.0)
        vol_hand = vol_shares / 100.0
        amt_yi = amt_yuan / 1e8
        vwap = round(amt_yuan / vol_shares, 3) if vol_shares > 0 and amt_yuan > 0 else 0.0
        eff_open = open_px if open_px > 0 else last_px
        open_pct = ((eff_open / pre_close - 1.0) * 100.0) if pre_close > 0 and eff_open > 0 else float("nan")
        rows.append(
            {
                "code": code,
                "name": name,
                "pre_close": pre_close,
                "open_px": eff_open,
                "last_px": last_px,
                "high_px": high_px,
                "low_px": low_px,
                "vwap": vwap,
                "open_pct": round(open_pct, 2),
                "vol_hand": vol_hand,
                "auc_amt_yi": round(amt_yi, 4),
                "bid1_px": float(f[11] or 0.0),
                "bid1_vol": float(f[10] or 0.0) / 100.0,
                "ask1_px": float(f[21] or 0.0) if len(f) > 21 else 0.0,
                "ask1_vol": float(f[20] or 0.0) / 100.0 if len(f) > 20 else 0.0,
                "source": "sina",
            }
        )
    return pd.DataFrame(rows)


def _fetch_em_ulist_batch(codes: list[str], timeout: float = 3.0) -> pd.DataFrame:
    secids = ",".join(em_secid(c) for c in codes)
    url = "https://push2.eastmoney.com/api/qt/ulist.np/get"
    s = build_session()
    params = {
        "fltt": 2,
        "invt": 2,
        "fields": "f12,f14,f2,f5,f6,f15,f16,f17,f18",
        "secids": secids,
    }
    resp = s.get(url, params=params, timeout=timeout)
    resp.raise_for_status()
    diff = (resp.json().get("data") or {}).get("diff") or []
    rows = []
    for it in diff:
        code = normalize_code(it.get("f12", ""))
        pre_c = float(it.get("f18") or 0.0)
        open_px = float(it.get("f17") or 0.0)
        last_px = float(it.get("f2") or 0.0)
        high_px = float(it.get("f15") or 0.0)
        low_px = float(it.get("f16") or 0.0)
        vol_hand = float(it.get("f5") or 0.0)
        amt_yuan = float(it.get("f6") or 0.0)
        vwap = round(amt_yuan / (vol_hand * 100.0), 3) if vol_hand > 0 and amt_yuan > 0 else 0.0
        eff_open = open_px if open_px > 0 else last_px
        open_pct = ((eff_open / pre_c - 1.0) * 100.0) if pre_c > 0 and eff_open > 0 else float("nan")
        rows.append(
            {
                "code": code,
                "name": str(it.get("f14") or "").strip(),
                "pre_close": pre_c,
                "open_px": eff_open,
                "last_px": last_px,
                "high_px": high_px,
                "low_px": low_px,
                "vwap": vwap,
                "open_pct": round(open_pct, 2),
                "vol_hand": vol_hand,
                "auc_amt_yi": round(amt_yuan / 1e8, 4),
                "bid1_px": 0.0,
                "bid1_vol": 0.0,
                "ask1_px": 0.0,
                "ask1_vol": 0.0,
                "source": "em_ulist",
            }
        )
    return pd.DataFrame(rows)


def fetch_auction_batch(codes: list[str]) -> pd.DataFrame:
    """3-tier ultra-fast 09:25 batch quote (< 2s for <= 80 stocks): Tencent -> Sina -> EM."""
    unique_codes = list(dict.fromkeys(normalize_code(c) for c in codes))
    if not unique_codes:
        return pd.DataFrame()
    t0 = time.time()
    for name, fn in [
        ("tencent", _fetch_tencent_batch),
        ("sina", _fetch_sina_batch),
        ("em_ulist", _fetch_em_ulist_batch),
    ]:
        try:
            df = fn(unique_codes)
            if not df.empty and (df["open_px"] > 0).any():
                log.info(
                    "Auction batch via %s: %d/%d quotes in %.2fs",
                    name, len(df), len(unique_codes), time.time() - t0,
                )
                return df
        except Exception as exc:
            log.warning("Auction source %s failed: %s", name, exc)
    raise RuntimeError("All 3 auction quote sources (Tencent/Sina/EM) failed")
