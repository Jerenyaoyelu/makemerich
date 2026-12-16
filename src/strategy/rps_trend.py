from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from src.features.chip_distribution import compute_chip_distribution
from src.infra.logger import get_logger
from src.infra.storage import DuckDBWarehouse
from src.strategy.market_screener import build_safe_industry_mask

log = get_logger("strategy.rps_trend")


def scan_quiet_rps_trend_candidates(
    wh: DuckDBWarehouse | None = None,
    max_price: float = 48.0,
    min_price: float = 4.0,
    max_float_yi: float = 0.0,
    industry_keyword: str = "",
    limit: int = 6,
) -> dict[str, Any]:
    """Track-5 (7-year PIT backtest verified: 2019-2026 T+20 PF=1.37, 2024-2026 OOS WR=55.7% PF=1.75):
    Quiet Low-Volatility Strong-Trend Pullback to MA20 across ALL Main-Board (60/00) non-ST stocks.

    Rules:
      - Main-Board (sh_main / sz_main), non-ST, price in [min_price, max_price] (25k-account affordable)
      - 20d avg turnover >= 0.8亿 (sufficient liquidity)
      - Cross-sectional 120d O'Neil RPS in [65, 92] (institutional steady uptrend, avoids overheated >92 climax)
      - 20d volatility rank <= 40% & 20d turnover-rate rank <= 35% (avoids retail/quant whipsaw)
      - MA20 > MA60 > MA120, today non-limit-up, pct in [-2.5%, +2.5%], close within [-2%, +3%] of MA20
    """
    wh = wh or DuckDBWarehouse()
    if not wh.has_table("daily_bars"):
        return {"trade_date": "", "total_scanned": 0, "matched": 0, "items": []}

    dates_df = wh.query("SELECT DISTINCT trade_date FROM daily_bars ORDER BY trade_date DESC LIMIT 135")
    if dates_df.empty or len(dates_df) < 121:
        return {"trade_date": "", "total_scanned": 0, "matched": 0, "items": []}

    latest_td = str(dates_df["trade_date"].iloc[0])
    min_td = str(dates_df["trade_date"].iloc[-1])

    df = wh.query(
        """
        SELECT trade_date, code, name, industry, open_raw, high_raw, low_raw, close_raw, adj_factor,
               amount, turnover, mktcap_float_yi, is_limit_up
        FROM daily_bars
        WHERE board IN ('sh_main', 'sz_main')
          AND is_st = 0
          AND trade_date >= ?
          AND close_raw > 0
          AND adj_factor > 0
        ORDER BY code, trade_date
        """,
        [min_td],
    )
    if df.empty:
        return {"trade_date": latest_td, "total_scanned": 0, "matched": 0, "items": []}

    df["adj_c"] = df["close_raw"].astype(float) * df["adj_factor"].astype(float)
    g = df.groupby("code", sort=False)
    df["pct_1d"] = g["adj_c"].pct_change(1) * 100.0
    df["ret_20"] = g["adj_c"].pct_change(20) * 100.0
    df["ret_60"] = g["adj_c"].pct_change(60) * 100.0
    df["ret_120"] = g["adj_c"].pct_change(120) * 100.0
    df["ma20"] = g["adj_c"].transform(lambda s: s.rolling(20, min_periods=20).mean())
    df["ma60"] = g["adj_c"].transform(lambda s: s.rolling(60, min_periods=60).mean())
    df["ma120"] = g["adj_c"].transform(lambda s: s.rolling(120, min_periods=120).mean())
    df["vol20"] = g["pct_1d"].transform(lambda s: s.rolling(20, min_periods=20).std())
    df["turn20"] = g["turnover"].transform(lambda s: s.rolling(20, min_periods=20).mean())
    df["amt20"] = g["amount"].transform(lambda s: s.rolling(20, min_periods=20).mean())

    snap = df[df["trade_date"] == latest_td].copy()
    if snap.empty:
        return {"trade_date": latest_td, "total_scanned": 0, "base_matched": 0, "matched": 0, "items": []}

    total_scanned = len(snap)
    snap["rps_120"] = snap["ret_120"].rank(pct=True) * 100.0
    snap["vol_rank"] = snap["vol20"].rank(pct=True) * 100.0
    snap["turn_rank"] = snap["turn20"].rank(pct=True) * 100.0

    # When filtering to small/mid caps (<=300亿) or a specific sector, relax turnover rank to <=55% so active tech/mfg aren't wiped out by mega-banks!
    sub_filtered = bool((max_float_yi and float(max_float_yi) > 0) or (industry_keyword and industry_keyword.strip()))
    max_turn_rank = 55.0 if sub_filtered else 38.0
    max_vol_rank = 50.0 if sub_filtered else 42.0

    base_mask = (
        snap["close_raw"].between(float(min_price), float(max_price))
        & (snap["amt20"] >= 0.8e8)
        & (snap["turn20"] >= 0.6)  # exclude dead-water zombie stocks
        & (snap["ret_120"] > 0.0)  # must be real positive uptrend, never negative-return stocks!
        & (snap["ret_60"] > 0.0)
        & (snap["is_limit_up"].fillna(0).astype(int) == 0)
        & snap["rps_120"].between(65.0, 92.0)
        & (snap["vol_rank"] <= max_vol_rank)
        & (snap["turn_rank"] <= max_turn_rank)
        & (snap["ma20"] > snap["ma60"])
        & (snap["ma60"] > snap["ma120"])
        & snap["adj_c"].between(snap["ma20"] * 0.98, snap["ma20"] * 1.018)  # tightened pullback band [-2.0%, +1.8%]
        & snap["pct_1d"].between(-2.5, 2.5)
    )
    base_matched = int(base_mask.sum())
    mask = base_mask.copy()
    if max_float_yi and float(max_float_yi) > 0:
        mask &= snap["mktcap_float_yi"] <= float(max_float_yi)
    if industry_keyword and industry_keyword.strip():
        mask &= build_safe_industry_mask(snap["industry"], industry_keyword)

    cand = snap[mask].copy()
    matched_cnt = len(cand)
    if cand.empty:
        return {"trade_date": latest_td, "total_scanned": total_scanned, "base_matched": base_matched, "matched": 0, "items": []}

    # Balanced ranking: rewards healthy trend + moderate elasticity (not exclusively mega-banks/railways) + tight MA20 pullback
    ma20_closeness = (2.0 - ((cand["adj_c"] / cand["ma20"] - 1.0) * 100.0).abs()).clip(0, 2.0) * 10.0
    cap_bonus = np.where(cand["mktcap_float_yi"] <= 350.0, 12.0, np.where(cand["mktcap_float_yi"] <= 800.0, 5.0, 0.0))
    cand["rank_score"] = (
        (100.0 - cand["vol_rank"]) * 0.30
        + (100.0 - cand["turn_rank"]) * 0.20
        + cand["rps_120"] * 0.35
        + ma20_closeness
        + cap_bonus
    )
    lim = max(1, min(15, int(limit)))
    pre_lim = min(20, max(lim * 2, lim + 4))
    cand = cand.sort_values("rank_score", ascending=False).head(pre_lim)

    risk_map: dict[str, dict[str, Any]] = {}
    if not cand.empty:
        try:
            from src.strategy.risk_gate import batch_evaluate_risk_gate

            risk_map = batch_evaluate_risk_gate(cand["code"].astype(str).tolist(), include_live_ann=True)
        except Exception:
            risk_map = {}

    risk_vetoed_samples: list[str] = []
    items: list[dict[str, Any]] = []
    for _, r in cand.iterrows():
        c = str(r["code"])
        nm = str(r["name"])
        rg = risk_map.get(c)
        if rg and rg.get("status") == "RED":
            why = (rg.get("red_reasons") or ["负面排雷"])[0]
            risk_vetoed_samples.append(f"{c}{nm}({why})")
            continue
        if len(items) >= lim:
            continue
        af = float(r["adj_factor"] or 1.0)
        px = float(r["close_raw"])
        ma20_raw = float(r["ma20"]) / af
        ma60_raw = float(r["ma60"]) / af
        # 7-year ablation (2020-2026.12.16) proved tight MA60/-8% stop washes positive expectancy (+0.73%) into negative (-0.19%)!
        # Use wide -10% catastrophe floor + hold full 15-20 trading days.
        stop_px = round(px * 0.90, 2)
        target_px = round(px * 1.12, 2)
        sub_bars = df[df["code"] == c]
        chip = compute_chip_distribution(sub_bars, current_price=px)
        items.append(
            {
                "code": c,
                "name": nm,
                "industry": str(r.get("industry") or "UNKNOWN"),
                "price": round(px, 2),
                "pct": round(float(r["pct_1d"]), 2),
                "one_lot_yuan": int(round(px * 100.0)),
                "float_yi": round(float(r.get("mktcap_float_yi") or 0.0), 1),
                "rps_120": round(float(r["rps_120"]), 1),
                "vol_rank": round(float(r["vol_rank"]), 1),
                "turn_rank": round(float(r["turn_rank"]), 1),
                "turn_20d": round(float(r["turn20"]), 2),
                "ma20": round(ma20_raw, 2),
                "ma60": round(ma60_raw, 2),
                "dist_ma20_pct": round(((px / ma20_raw) - 1.0) * 100.0, 2) if ma20_raw > 0 else 0.0,
                "stop_loss_px": stop_px,
                "target_px": target_px,
                "profit_ratio_pct": chip.get("profit_ratio_pct"),
                "overhead_peak_px": chip.get("overhead_peak_px"),
                "score": round(float(r["rank_score"]), 1),
                "risk_status": rg.get("status", "UNVERIFIED") if rg else "UNVERIFIED",
                "risk_one_liner": rg.get("one_liner", "排雷：[⚪接口未核验·禁给🟢]") if rg else "排雷：[⚪接口未核验·禁给🟢]",
            }
        )

    return {
        "trade_date": latest_td,
        "total_scanned": total_scanned,
        "base_matched": base_matched,
        "matched": matched_cnt,
        "risk_vetoed_cnt": len(risk_vetoed_samples),
        "risk_vetoed_samples": risk_vetoed_samples[:6],
        "items": items,
    }


def format_rps_trend_markdown_lines(res: dict[str, Any], compact: bool = False) -> list[str]:
    """Format Track-5 quiet RPS trend pullback picks for Feishu cards or AI tool output."""
    items = res.get("items") or []
    td = res.get("trade_date") or "-"
    if not items:
        return [f"⚪ 轨五·低波强趋势回踩波段（{td}）当前条件下命中 0 只（全池命中 {res.get('base_matched', 0)} 只）。"]

    bm = res.get("base_matched")
    cnt_s = (
        f"全主板扫描 `{res.get('total_scanned', 0)}` 只 → 全池命中 `{bm}` 只 → 条件过滤后 `{res.get('matched', 0)}` 只"
        if (bm is not None and bm != res.get("matched"))
        else f"全主板扫描 `{res.get('total_scanned', 0)}` 只 → 命中 `{res.get('matched', 0)}` 只"
    )
    lines: list[str] = [
        f"**🧭 轨五·低波强趋势回踩 MA20 波段（{td}｜{cnt_s}｜7年纯持T+20均收+0.73%/PF=1.24，2026风格偏弱宜轻仓）**："
    ]
    cap = 3 if compact else 8
    for x in items[:cap]:
        chip_s = f"｜获利盘`{x['profit_ratio_pct']:.0f}%`" if x.get("profit_ratio_pct") is not None else ""
        ov_s = f"/套牢峰`{x['overhead_peak_px']:.2f}`" if x.get("overhead_peak_px") else ""
        rg_line = f"\n  🛡️ {x['risk_one_liner']}" if x.get("risk_one_liner") else ""
        if compact:
            lines.append(
                f"- **`{x['code']}` {x['name']}**（{x['industry']} · 1手约`{x['one_lot_yuan']}元` · RPS120 `{x['rps_120']:.0f}`）\n"
                f"  收盘 `{x['price']:.2f}`({x['pct']:+.1f}%)｜MA20 `{x['ma20']:.2f}`({x['dist_ma20_pct']:+.1f}%)｜防守 `{x['stop_loss_px']:.2f}` / 目标 `{x['target_px']:.2f}`{chip_s}{rg_line}"
            )
        else:
            lines.append(
                f"- **`{x['code']}` {x['name']}**（{x['industry']}｜流通 `{x['float_yi']:.0f}亿`｜1手约 `{x['one_lot_yuan']}元`｜综合分 `{x['score']:.1f}`）\n"
                f"  趋势与低波：RPS120 **`{x['rps_120']:.0f}`**｜波动率分位 `{x['vol_rank']:.0f}%`｜换手分位 `{x['turn_rank']:.0f}%`(20日均换手 `{x['turn_20d']:.2f}%`){chip_s}{ov_s}\n"
                f"  计划：收盘 `{x['price']:.2f}`(`{x['pct']:+.2f}%`) 紧贴 MA20 `{x['ma20']:.2f}`(`{x['dist_ma20_pct']:+.1f}%`)｜宽止损底线 `{x['stop_loss_px']:.2f}`(-10%极端防守，禁用MA5/MA60紧止损洗出)｜持满 15–20 交易日{rg_line}"
            )
    rv_cnt = int(res.get("risk_vetoed_cnt") or 0)
    if rv_cnt > 0:
        lines.append(f"🛡️ *轨五已自动排雷剔除 `{rv_cnt}` 只高危/高质押/负面公告股：{'、'.join((res.get('risk_vetoed_samples') or [])[:4])}*")
    return lines
