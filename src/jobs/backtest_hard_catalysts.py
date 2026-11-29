from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
import math
import re
import time

import duckdb
import numpy as np
import pandas as pd

from src.backtest.simulator import BacktestConfig, run_path_dependent_backtest
from src.backtest.stats import evaluate_strategy_admission
from src.features.capital_score import compute_pure_pit_capital_score
from src.features.market_regime import compute_market_regime_history
from src.infra.calendar import map_publish_ts_to_trade_date, normalize_code
from src.infra.http_client import build_session
from src.infra.logger import get_logger
from src.infra.storage import DuckDBWarehouse, OpsDB, write_partitioned_by_year

log = get_logger("jobs.hard_catalysts")

CNINFO_URL = "http://www.cninfo.com.cn/new/hisAnnouncement/query"
CNINFO_HEADERS = {
    "Referer": "http://www.cninfo.com.cn/new/commonUrl/pageOfSearch?url=disclosure/list/search",
    "X-Requested-With": "XMLHttpRequest",
}

SEARCH_QUERIES = [
    ("L1_CONTROL_CHANGE", "控制权变更"),
    ("L1_CONTROL_CHANGE", "实际控制人变更"),
    ("L1_CONTROL_CHANGE", "控股权变更"),
    ("L1_RESTRUCTURE", "重大资产重组预案"),
    ("L1_RESTRUCTURE", "筹划重大资产重组"),
    ("L1_ACQUISITION", "收购报告书摘要"),
]

NOISE_RE = re.compile(
    r"进展|终止|取消|不构成|完成过户|实施完毕|问询函|关注函|回复|法律意见书|核查意见|"
    r"独立财务顾问|审计报告|评估报告|更正|补充公告|提示性公告.*完成|已过户|交割完成|"
    r"减持|质押|诉讼|风险提示|异常波动|延期|撤销|撤回|核查|督导|持续督导"
)


def _fetch_cninfo_page(keyword: str, year: int, page: int, page_size: int = 30) -> tuple[int, list[dict]]:
    s = build_session(CNINFO_HEADERS)
    se_date = f"{year}-01-01~{year}-12-31"
    data = {
        "pageNum": page,
        "pageSize": page_size,
        "column": "szse",
        "tabName": "fulltext",
        "searchkey": keyword,
        "seDate": se_date,
        "isHLtitle": "false",
    }
    for attempt in range(3):
        try:
            r = s.post(CNINFO_URL, data=data, timeout=12)
            r.raise_for_status()
            j = r.json()
            total = int(j.get("totalRecordNum") or 0)
            anns = j.get("announcements") or []
            return total, anns
        except Exception:
            if attempt == 2:
                return 0, []
            time.sleep(0.5 * (attempt + 1))
    return 0, []


def backfill_cninfo_catalysts(start_year: int = 2019, end_year: int = 2026) -> pd.DataFrame:
    """Pull official CSRC CNINFO hard-catalyst announcements (2019-2026) with exact ms timestamps."""
    all_rows = []
    tasks = []
    for cat, kw in SEARCH_QUERIES:
        for yr in range(start_year, end_year + 1):
            total, first = _fetch_cninfo_page(kw, yr, 1, page_size=30)
            for it in first:
                all_rows.append((cat, kw, it))
            pages = min(math.ceil(total / 30), 35)  # cap 1050 per kw/year to stay polite
            for p in range(2, pages + 1):
                tasks.append((cat, kw, yr, p))
        log.info("CNINFO scanned page 1 for %s (%s): queued %d pages so far", cat, kw, len(tasks))

    if tasks:
        with ThreadPoolExecutor(max_workers=10) as ex:
            futs = {ex.submit(_fetch_cninfo_page, kw, yr, p, 30): (cat, kw) for (cat, kw, yr, p) in tasks}
            done = 0
            for f in as_completed(futs):
                done += 1
                cat, kw = futs[f]
                try:
                    _, anns = f.result()
                    for it in anns:
                        all_rows.append((cat, kw, it))
                except Exception:
                    pass
                if done % 200 == 0 or done == len(tasks):
                    log.info("CNINFO fetch progress: %d/%d pages (raw rows=%d)", done, len(tasks), len(all_rows))

    records = []
    for cat, kw, it in all_rows:
        code = normalize_code(it.get("secCode", ""))
        if not code or len(code) != 6:
            continue
        title = str(it.get("announcementTitle") or "").strip()
        ann_id = str(it.get("announcementId") or "")
        ts_ms = it.get("announcementTime")
        if not ts_ms:
            continue
        pub_ts = datetime.fromtimestamp(int(ts_ms) / 1000.0).strftime("%Y-%m-%d %H:%M:%S")
        is_noise = int(bool(NOISE_RE.search(title)))
        records.append(
            {
                "ann_id": ann_id,
                "code": code,
                "name": str(it.get("secName") or "").strip(),
                "publish_ts": pub_ts,
                "title": title,
                "catalyst_type": cat,
                "keyword": kw,
                "is_excluded": is_noise,
                "is_neg_veto": 0,
            }
        )

    df = pd.DataFrame(records).drop_duplicates(subset=["ann_id"]).reset_index(drop=True)
    log.info("CNINFO raw unique announcements: %d (clean first-pass non-noise: %d)", len(df), int((df["is_excluded"] == 0).sum()))
    return df


def run_event_driven_audit() -> dict:
    wh = DuckDBWarehouse()
    ops = OpsDB()
    idx_df = wh.query("SELECT trade_date FROM index_bars WHERE index_key='sh_main' ORDER BY trade_date")
    tdates = idx_df["trade_date"].tolist()
    td_to_idx = {d: i for i, d in enumerate(tdates)}

    # 1. Fetch & persist official CNINFO hard-catalyst dataset (2019-2026)
    raw_ann = backfill_cninfo_catalysts(2019, 2026)
    raw_ann["effective_trade_date"] = [map_publish_ts_to_trade_date(ts, tdates) for ts in raw_ann["publish_ts"]]
    raw_ann = raw_ann.dropna(subset=["effective_trade_date"]).copy()
    write_partitioned_by_year(raw_ann, "announcements", date_col="effective_trade_date", dedup_keys=["ann_id"])

    # Clean & deduplicate to FIRST catalyst announcement per stock per 60 trading days!
    clean = raw_ann[raw_ann["is_excluded"] == 0].sort_values(["code", "effective_trade_date", "publish_ts"]).copy()
    clean["td_idx"] = clean["effective_trade_date"].map(td_to_idx)
    clean = clean.dropna(subset=["td_idx"]).copy()
    clean["td_idx"] = clean["td_idx"].astype(int)

    first_rows = []
    for code, grp in clean.groupby("code"):
        last_idx = -999
        for _, r in grp.iterrows():
            if r["td_idx"] - last_idx >= 60:
                first_rows.append(r)
                last_idx = r["td_idx"]
    ev_df = pd.DataFrame(first_rows).reset_index(drop=True)
    # Signal date for simulator (which enters on signal_date + 1) is the trading day BEFORE effective_trade_date!
    ev_df["signal_date"] = [tdates[i - 1] if i > 0 else None for i in ev_df["td_idx"]]
    ev_df = ev_df.dropna(subset=["signal_date"]).copy()
    log.info("Clean first-time (60d dedup) hard-catalyst events (2019-2026): %d", len(ev_df))

    # 2. Load main-board bars & PIT holders & regime
    bars = wh.query(
        """
        SELECT trade_date, code, name, board, is_st, industry,
               open_raw, high_raw, low_raw, close_raw, pre_close_raw, adj_factor,
               pct, vol, amount, turnover, mktcap_float_yi,
               is_limit_up, is_limit_down, is_yizi_up, is_yizi_down, streak_days
        FROM daily_bars
        WHERE trade_date >= '2018-10-01'
        ORDER BY code, trade_date
        """
    )
    reg_df = compute_market_regime_history(bars)

    # Filter events to non-ST main-board stocks present in daily_bars
    main_bars = bars[(bars["board"].isin(["sh_main", "sz_main"])) & (bars["is_st"] == 0)].sort_values(["code", "trade_date"]).copy()
    # Pre-compute forward 60d max streak & peak gain for monster-rate lift check!
    main_bars["cum_f"] = main_bars.groupby("code")["pct"].transform(lambda s: (1.0 + s.fillna(0.0) / 100.0).clip(lower=0.1).cumprod())
    main_bars["adj_factor"] = np.where(main_bars["close_raw"] > 0, main_bars["cum_f"] / main_bars["close_raw"], 1.0)

    # Pre-signal bar info (signal_date = day before effective_trade_date)
    pre_snap = main_bars[["trade_date", "code", "close_raw", "mktcap_float_yi", "is_limit_up"]].rename(columns={"trade_date": "signal_date"})
    ev_main = ev_df.merge(pre_snap, on=["signal_date", "code"], how="inner")
    ev_main = ev_main.merge(reg_df[["trade_date", "state", "fb_cnt"]].rename(columns={"trade_date": "signal_date"}), on="signal_date", how="left")

    # Join PIT holders strictly as of signal_date
    con = duckdb.connect(":memory:")
    con.register("ev_main", ev_main)
    h_glob = wh.table_glob("holders_pit")
    con.execute(f"CREATE VIEW hp AS SELECT code, effective_date, free_float_locked_pct, inst_ratio_pct FROM read_parquet('{h_glob}') ORDER BY code, effective_date")
    ev_main = con.execute("SELECT e.*, h.free_float_locked_pct, h.inst_ratio_pct FROM ev_main e ASOF LEFT JOIN hp h ON e.code = h.code AND e.signal_date >= h.effective_date").df()
    con.close()

    ev_main["pit_free_yi"] = ev_main["mktcap_float_yi"] * (1.0 - ev_main["free_float_locked_pct"].fillna(30.0).clip(0, 95) / 100.0)
    ev_main["year"] = ev_main["effective_trade_date"].str[:4].astype(int)

    # Check forward 30d monster rate (streak >= 5 or peak gain >= 50%/100%) on these hard-catalyst events!
    fwd_stats = []
    bar_groups = {c: g.reset_index(drop=True) for c, g in main_bars.groupby("code")}
    for _, r in ev_main.iterrows():
        g = bar_groups.get(r["code"])
        if g is None:
            continue
        m = g.index[g["trade_date"] == r["effective_trade_date"]].tolist()
        if not m:
            continue
        i0 = m[0]
        win = g.iloc[i0 : min(i0 + 60, len(g))]
        if win.empty:
            continue
        base_f = g.iloc[max(0, i0 - 1)]["cum_f"]
        peak_g = float(win["cum_f"].max() / base_f - 1.0) if base_f > 0 else 0.0
        max_st = int(win["streak_days"].max())
        eff_yizi = int(g.iloc[i0]["is_yizi_up"])
        eff_lu = int(g.iloc[i0]["is_limit_up"])
        fwd_stats.append(
            {
                "ann_id": r["ann_id"],
                "eff_yizi": eff_yizi,
                "eff_lu": eff_lu,
                "max_streak60": max_st,
                "peak_gain60": peak_g,
            }
        )
    ev_main = ev_main.merge(pd.DataFrame(fwd_stats), on="ann_id", how="inner")

    print("\n" + "=" * 120)
    print("PART 1: HARD-CATALYST EVENT MONSTER-CREATION POWER (2019-2026 Official CNINFO | Main Non-ST)")
    print("=" * 120)
    for cat in ["ALL", "L1_CONTROL_CHANGE", "L1_RESTRUCTURE", "L1_ACQUISITION"]:
        sub = ev_main if cat == "ALL" else ev_main[ev_main["catalyst_type"] == cat]
        if sub.empty:
            continue
        print(
            f"  {cat:20s}: n={len(sub):4d} | 生效日涨停={sub['eff_lu'].mean()*100:5.1f}% | 生效日一字={sub['eff_yizi'].mean()*100:4.1f}% "
            f"| 60日出3+板={(sub['max_streak60']>=3).mean()*100:5.1f}% | 60日出5+板={(sub['max_streak60']>=5).mean()*100:5.2f}% "
            f"| 60日翻倍={(sub['peak_gain60']>=1.0).mean()*100:5.2f}% | 中位峰值涨幅={sub['peak_gain60'].median()*100:+5.1f}%"
        )
    small_low = ev_main[(ev_main["pit_free_yi"] < 25) & (ev_main["close_raw"] < 12) & (ev_main["inst_ratio_pct"].fillna(2) < 1.5)]
    print(
        f"  {'硬催化 + 潜龙容器':18s}: n={len(small_low):4d} | 生效日涨停={small_low['eff_lu'].mean()*100:5.1f}% | 生效日一字={small_low['eff_yizi'].mean()*100:4.1f}% "
        f"| 60日出3+板={(small_low['max_streak60']>=3).mean()*100:5.1f}% | 60日出5+板={(small_low['max_streak60']>=5).mean()*100:5.2f}% "
        f"| 60日翻倍={(small_low['peak_gain60']>=1.0).mean()*100:5.2f}% | 中位峰值涨幅={small_low['peak_gain60'].median()*100:+5.1f}%"
    )

    # 3. Strictly executable path-dependent backtest (Buy at effective_trade_date OPEN, skipping yizi-up!)
    print("\n" + "=" * 120)
    print("PART 2: EXECUTABLE PATH-DEPENDENT BACKTEST ON HARD-CATALYST EVENTS (T_eff OPEN | 0.4% RT Slippage + Stamp Duty | Yizi-Down Carry)")
    print("=" * 120)
    sig_all = ev_main.rename(columns={"signal_date": "trade_date"})
    non_s0 = sig_all["state"] != "S0_MELTDOWN"

    bt_cases = [
        ("E1_全量硬催化(控股权/重组/收购)_公告生效日开盘买_5日卖", sig_all[non_s0], BacktestConfig(entry_mode="T1_OPEN", exit_mode="FIXED_5D", open_pct_min=-5.0, open_pct_max=8.0, hard_stop_pct=None, slippage_one_side=0.002)),
        ("E2_全量硬催化_公告生效日开盘买_MA5趋势持仓卖", sig_all[non_s0], BacktestConfig(entry_mode="T1_OPEN", exit_mode="MA5_CLOSE", open_pct_min=-5.0, open_pct_max=8.0, hard_stop_pct=None, max_hold_days=30, slippage_one_side=0.002)),
        ("E3_全量硬催化_公告生效日开盘买_涨停锁仓断板次开卖", sig_all[non_s0], BacktestConfig(entry_mode="T1_OPEN", exit_mode="BREAK_NEXT_OPEN", open_pct_min=-5.0, open_pct_max=8.0, hard_stop_pct=None, slippage_one_side=0.002)),
        ("E4_硬催化+潜龙容器(自由盘<30亿+低价<15+机构<2%)_生效日开盘买_MA5卖", sig_all[non_s0 & (sig_all["pit_free_yi"] < 30) & (sig_all["close_raw"] < 15) & (sig_all["inst_ratio_pct"].fillna(2) < 2.0)], BacktestConfig(entry_mode="T1_OPEN", exit_mode="MA5_CLOSE", open_pct_min=-5.0, open_pct_max=8.0, hard_stop_pct=None, max_hold_days=30, slippage_one_side=0.002)),
        ("E5_硬催化+潜龙容器_生效日温和开盘(-3~+4%未透支)_MA5卖", sig_all[non_s0 & (sig_all["pit_free_yi"] < 30) & (sig_all["close_raw"] < 15) & (sig_all["inst_ratio_pct"].fillna(2) < 2.0)], BacktestConfig(entry_mode="T1_OPEN", exit_mode="MA5_CLOSE", open_pct_min=-3.0, open_pct_max=4.0, hard_stop_pct=None, max_hold_days=30, slippage_one_side=0.002)),
        ("E6_仅控制权变更(L1_CONTROL)_生效日开盘(-5~+8%)_MA5卖", sig_all[non_s0 & (sig_all["catalyst_type"] == "L1_CONTROL_CHANGE")], BacktestConfig(entry_mode="T1_OPEN", exit_mode="MA5_CLOSE", open_pct_min=-5.0, open_pct_max=8.0, hard_stop_pct=None, max_hold_days=30, slippage_one_side=0.002)),
        ("E7_仅重大资产重组(L1_RESTRUCTURE)_生效日开盘(-5~+8%)_MA5卖", sig_all[non_s0 & (sig_all["catalyst_type"] == "L1_RESTRUCTURE")], BacktestConfig(entry_mode="T1_OPEN", exit_mode="MA5_CLOSE", open_pct_min=-5.0, open_pct_max=8.0, hard_stop_pct=None, max_hold_days=30, slippage_one_side=0.002)),
        ("E8_硬催化+潜龙容器_生效日高开未封一字(+4~+9.5%)_MA5卖", sig_all[non_s0 & (sig_all["pit_free_yi"] < 30) & (sig_all["close_raw"] < 15)], BacktestConfig(entry_mode="T1_OPEN", exit_mode="MA5_CLOSE", open_pct_min=4.0, open_pct_max=9.5, hard_stop_pct=None, max_hold_days=30, slippage_one_side=0.002)),
    ]

    now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    out_results = []
    for name, sigs, cfg in bt_cases:
        trades = run_path_dependent_backtest(sigs[["trade_date", "code"]], main_bars, cfg)
        m = evaluate_strategy_admission(trades, name)
        out_results.append(m)
        ops.save_backtest_report(f"ev_{abs(hash(name)) % 1000000}", now_str, name, m["passed_admission"], m)
        tag = "PASS ✅" if m["passed_admission"] else "FAIL ❌"
        print(
            f"[{tag}] {name}\n"
            f"   n={m['n']:5d} | Mean={m.get('mean_pct',0):+6.2f}% [{m.get('ci_low_pct',0):+5.2f}%, {m.get('ci_high_pct',0):+5.2f}%] (p={m.get('p_value',1):.4f}) "
            f"| Med={m.get('med_pct',0):+5.2f}% | WR={m.get('win_rate_pct',0):4.1f}% | PL={m.get('pl_ratio',0):.2f} "
            f"| IS={m.get('is_mean_pct',0):+5.2f}% / OOS={m.get('oos_mean_pct',0):+5.2f}% | NoTop2={m.get('mean_no_top2_pct',0):+5.2f}% | NoBestM={m.get('mean_no_best_month_pct',0):+5.2f}%"
        )
        if not m["passed_admission"]:
            print(f"   └─ 否决原因: {'; '.join(m['fail_reasons'])}")

    return {"events_total": len(ev_main), "results": out_results}


if __name__ == "__main__":
    run_event_driven_audit()
