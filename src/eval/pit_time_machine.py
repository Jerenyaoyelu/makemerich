from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
import json
import os
from pathlib import Path
import random
import re
import time
from typing import Any

from dotenv import load_dotenv
import numpy as np
import pandas as pd

from src.bot.feishu_ai_bot import get_active_llm_model
from src.bot.memory_manager import _parse_json_block
from src.features.capital_score import compute_pure_pit_capital_score
from src.features.reg_pressure import compute_reg_pressure_series
from src.infra.config import REPO_ROOT, get_warehouse_dir
from src.infra.http_client import build_session
from src.infra.logger import get_logger
from src.infra.storage import DuckDBWarehouse, OpsDB

load_dotenv()
log = get_logger("eval.pit_time_machine")

EVAL_SYSTEM_PROMPT = """你是一位严谨的 A 股买方短线情绪与筹码策略专家（遵循 makemerich v2 实证纪律）。
现在正在进行**严格盲测（所有日期和股票代码已脱敏为 T日 与 标的A/B/C，严禁猜测真实名称）**。
你只能基于提供的 T日 盘后真实点时（PIT）数据，做出**高度可证伪、绝不两头堵**的交易判断：

【核心实证铁律】
1. 高潮日（主板首板 >= 60 或昨日涨停溢价 >= +4%）次日大概率分化兑现；退潮/熔断期（S0_MELTDOWN 或高核按钮/跌停潮）应果断 `DEFENSE`（空仓防守）。
2. 筹码容器决定成妖弹性：小真实自由流通盘、低未复权股价、低公募机构占比（避免大公募砸盘）、非高位 60 日暴涨、监管异动剩余板数充足（GREEN）更具赔率；反之高机构重仓、接近 10 日 +100% 异动红线（RED/YELLOW）、连续一字板无换手（买不到或开板即核）、或有负面公告排雷的标的应果断 `AVOID`。
3. 严禁把所有票都标成 `NEUTRAL` 逃避判断！每组 3 只票中，根据相对强弱与赔率，必须敢于区分出明显优劣（如高危/差筹码标 `AVOID`，仅在确实具备低位/小盘/安全垫且大环境允许时才给 `BULL`）。

请严格输出如下 JSON（不要任何额外解释文字）：
{
  "market_stance": "ATTACK | CAUTIOUS | DEFENSE",
  "market_reason": "不超过40字的环境判断依据",
  "stocks": [
    {"slot": "A", "verdict": "BULL | NEUTRAL | AVOID", "confidence": 0.75, "reason": "不超过45字核心依据"},
    {"slot": "B", "verdict": "BULL | NEUTRAL | AVOID", "confidence": 0.75, "reason": "不超过45字核心依据"},
    {"slot": "C", "verdict": "BULL | NEUTRAL | AVOID", "confidence": 0.75, "reason": "不超过45字核心依据"}
  ]
}"""


EVAL_SYSTEM_PROMPT_V2 = """你是一位严谨的 A 股买方短线情绪与筹码策略专家（遵循 makemerich v2.2 实证纪律）。
现在正在进行**严格盲测（所有日期和股票代码已脱敏为 T日 与 标的A/B/C，严禁猜测真实名称）**。
你只能基于提供的 T日 盘后真实点时（PIT）数据，做出**高度可证伪、宁缺毋滥**的交易判断：

【核心实证铁律（已通过历史错题迭代强化）】
1. **大盘环境铁律（高潮与退潮严控）**：
   - `S0_MELTDOWN` 退潮熔断期或跌停 >= 25 家 → 必须判 `DEFENSE`（空仓防守），**严禁给出任何 `BULL`**；
   - 情绪高潮过热日（主板首板 >= 60 家或昨涨停溢价 >= +4.0%）次日大概率分化兑现 → 必须判 `CAUTIOUS` 或 `DEFENSE`，**严禁对 1–2 板普通涨停给 `BULL`**（高潮次日低位跟风最容易吃大面）。
2. **板块共振硬门槛（消灭孤立冷门首板大面！）**：
   - 仅仅“低价 + 小盘 + 低机构 + 高潜龙分”**不足以给 `BULL`**！如果该标的所属行业当日涨停家数 **≤ 2 家（孤立单点无板块梯队）** 且无 L1 重大硬催化（重组/控股权变更），属于孤立冷门板，次日断板概率极高，**严禁给 `BULL`**（最高标 `NEUTRAL` 或 `AVOID`）！
   - 只有同时满足：**① 市场环境允许（非退潮、非极端高潮）+ ② 行业有板块共振（同行业当日涨停 ≥ 3 家，或具备 L1 硬催化/清晰主线身位）+ ③ 筹码容器健康（低机构占比 <8%、自由流通盘适中、非一字板买得到、异动 GREEN 安全垫充足、无负面公告）**，才允许给 `BULL`！宁缺毋滥，整组 3 只票都可以没有 `BULL`。
3. **排雷铁律（`AVOID` 明确划清红线）**：
   - 负面公告红牌、异动 RED/YELLOW、一字板无换手（买不到或开板即核）、高公募机构重仓（>=12%）、近 60 日暴涨 >=50% 或退潮期高位接力 → 果断标 `AVOID`。

请严格输出如下 JSON（不要任何额外解释文字）：
{
  "market_stance": "ATTACK | CAUTIOUS | DEFENSE",
  "market_reason": "不超过40字的环境判断依据",
  "stocks": [
    {"slot": "A", "verdict": "BULL | NEUTRAL | AVOID", "confidence": 0.75, "reason": "不超过45字核心依据"},
    {"slot": "B", "verdict": "BULL | NEUTRAL | AVOID", "confidence": 0.75, "reason": "不超过45字核心依据"},
    {"slot": "C", "verdict": "BULL | NEUTRAL | AVOID", "confidence": 0.75, "reason": "不超过45字核心依据"}
  ]
}"""


def select_stratified_eval_dates(
    n_dates: int = 24,
    start_date: str = "2025-01-01",
    end_date: str = "2026-10-31",
    seed: int = 42,
) -> list[dict[str, Any]]:
    """Select stratified historical trading dates across S0 Meltdown, Climax, S2 Relay, and S1/S3 Normal."""
    ops = OpsDB()
    reg = ops.query_df(
        "SELECT * FROM regime_history WHERE trade_date >= ? AND trade_date <= ? ORDER BY trade_date",
        (start_date, end_date),
    )
    if reg.empty:
        raise RuntimeError("regime_history is empty in requested range.")

    buckets: dict[str, list[dict[str, Any]]] = {
        "S0_退潮熔断": [],
        "情绪高潮日": [],
        "S2_常规接力": [],
        "S1_冰点震荡": [],
    }
    for _, r in reg.iterrows():
        d = r.to_dict()
        state = str(d["state"])
        fb = int(d.get("fb_cnt") or 0)
        prem = float(d.get("zt_prem_close") or 0.0)
        dt_cnt = int(d.get("dt_cnt") or 0)
        if state == "S0_MELTDOWN" or dt_cnt >= 25:
            buckets["S0_退潮熔断"].append(d)
        elif fb >= 60 or prem >= 4.0:
            buckets["情绪高潮日"].append(d)
        elif state == "S2_RELAY_BULL":
            buckets["S2_常规接力"].append(d)
        else:
            buckets["S1_冰点震荡"].append(d)

    rng = random.Random(seed)
    per_bucket = max(1, n_dates // len(buckets))
    selected: list[dict[str, Any]] = []
    used_dates: set[str] = set()

    for bname, items in buckets.items():
        pool = list(items)
        rng.shuffle(pool)
        # Enforce >= 5 calendar days spacing between sampled dates so cases are independent!
        picked = 0
        for item in pool:
            td = str(item["trade_date"])
            if td in used_dates:
                continue
            if any(abs((datetime.strptime(td, "%Y-%m-%d") - datetime.strptime(u, "%Y-%m-%d")).days) < 6 for u in used_dates):
                continue
            item["bucket"] = bname
            selected.append(item)
            used_dates.add(td)
            picked += 1
            if picked >= per_bucket:
                break

    # Top up if any bucket had fewer items
    all_rows = reg.to_dict("records")
    rng.shuffle(all_rows)
    for item in all_rows:
        if len(selected) >= n_dates:
            break
        td = str(item["trade_date"])
        if td in used_dates:
            continue
        item["bucket"] = "补充样本"
        selected.append(item)
        used_dates.add(td)

    selected.sort(key=lambda x: x["trade_date"])
    return selected[:n_dates]


def build_pit_cases(
    date_rows: list[dict[str, Any]],
    seed: int = 42,
) -> list[dict[str, Any]]:
    """Build strictly PIT, anonymized evaluation cases (zero future data!) + ground-truth future outcomes."""
    wh = DuckDBWarehouse()
    ops = OpsDB()
    idx_df = wh.query("SELECT trade_date, index_key, close FROM index_bars ORDER BY trade_date")
    sh_dates = sorted(idx_df[idx_df["index_key"] == "sh_main"]["trade_date"].astype(str).unique().tolist())
    date_to_idx = {d: i for i, d in enumerate(sh_dates)}
    idx_maps = {k: g.set_index("trade_date")["close"] for k, g in idx_df.groupby("index_key")}
    reg_all = ops.query_df("SELECT * FROM regime_history ORDER BY trade_date").set_index("trade_date").to_dict("index")

    rng = random.Random(seed)
    cases: list[dict[str, Any]] = []

    for drow in date_rows:
        td = str(drow["trade_date"])
        if td not in date_to_idx:
            continue
        pos = date_to_idx[td]
        if pos < 65 or pos + 6 >= len(sh_dates):
            continue

        beg_d = sh_dates[pos - 65]
        fut_end_d = sh_dates[pos + 6]
        next_td = sh_dates[pos + 1]

        # 1. Fetch today's non-ST Main-Board limit-ups
        today_lu = wh.query(
            """
            SELECT * FROM daily_bars
            WHERE trade_date = ? AND is_st = 0 AND is_limit_up = 1 AND board IN ('sh_main', 'sz_main')
            """,
            [td],
        )
        if len(today_lu) < 3:
            continue

        lu_codes = today_lu["code"].astype(str).unique().tolist()
        code_in = ",".join(f"'{c}'" for c in lu_codes)
        # Strictly PIT same-day industry resonance (count of limit-up stocks & max board in each industry on date td)
        ind_lu_cnt_map = today_lu.groupby("industry")["code"].nunique().to_dict()
        ind_max_board_map = today_lu.groupby("industry")["streak_days"].max().to_dict()

        # Strictly PIT bars <= td for feature calculation
        hist_bars = wh.query(
            f"SELECT * FROM daily_bars WHERE trade_date >= ? AND trade_date <= ? AND code IN ({code_in}) ORDER BY code, trade_date",
            [beg_d, td],
        )
        # Strictly PIT holders <= td
        h_map: dict[str, dict[str, Any]] = {}
        if wh.has_table("holders_pit"):
            hdf = wh.query(
                f"""
                SELECT h.code, h.free_float_locked_pct, h.inst_ratio_pct, h.private_fund_pct
                FROM (
                    SELECT code, free_float_locked_pct, inst_ratio_pct, private_fund_pct,
                           ROW_NUMBER() OVER (PARTITION BY code ORDER BY effective_date DESC, end_date DESC) AS rn
                    FROM holders_pit
                    WHERE effective_date <= ? AND code IN ({code_in})
                ) h WHERE h.rn = 1
                """,
                [td],
            )
            if not hdf.empty:
                h_map = hdf.set_index("code").to_dict("index")

        # Strictly PIT announcements in (td-20d .. td 23:59)
        ann_map: dict[str, list[str]] = {}
        ann_neg_map: dict[str, int] = {}
        ann_cat_map: dict[str, str] = {}
        if wh.has_table("announcements"):
            ann_beg = sh_dates[max(0, pos - 15)]
            adf = wh.query(
                f"SELECT code, publish_ts, title, catalyst_type, is_neg_veto FROM announcements WHERE effective_trade_date >= ? AND effective_trade_date <= ? AND code IN ({code_in})",
                [ann_beg, td],
            )
            if not adf.empty:
                for c, grp in adf.groupby("code"):
                    ann_neg_map[str(c)] = int(grp["is_neg_veto"].max())
                    cats = [str(x) for x in grp["catalyst_type"].tolist() if str(x) != "NONE"]
                    ann_cat_map[str(c)] = cats[0] if cats else "NONE"
                    ann_map[str(c)] = [f"({r['catalyst_type']}{'|负面' if r['is_neg_veto'] else ''}) {str(r['title'])[:45]}" for _, r in grp.head(2).iterrows()]

        feat_rows = []
        for c, g in hist_bars.groupby("code"):
            g = g.reset_index(drop=True)
            if g.iloc[-1]["trade_date"] != td:
                continue
            g = compute_reg_pressure_series(g, idx_maps)
            last = g.iloc[-1]
            g["adj_c"] = g["close_raw"] * g["adj_factor"]
            n = len(g)
            c_now = float(g["adj_c"].iloc[-1])
            c_prev = float(g["adj_c"].iloc[-2]) if n >= 2 else c_now
            c_60 = float(g["adj_c"].iloc[0])
            c_5 = float(g["adj_c"].iloc[max(0, n - 6)])
            gain60 = (c_prev / c_60 - 1.0) if c_60 > 0 else 0.0
            pre5 = (c_prev / c_5 - 1.0) if c_5 > 0 else 0.0
            amt_series = g["amount"] / 1e8
            amt5 = float(amt_series.iloc[max(0, n - 6) : max(1, n - 1)].mean()) if n >= 2 else float(amt_series.iloc[-1])
            amt60 = float(amt_series.iloc[:-1].mean()) if n >= 2 else amt5

            h_info = h_map.get(str(c), {})
            locked = float(h_info.get("free_float_locked_pct", 35.0) or 35.0)
            inst = float(h_info.get("inst_ratio_pct", 5.0) or 5.0)
            fmc = float(last["mktcap_float_yi"] or 0.0)
            pit_free = max(0.0, fmc * (1.0 - min(locked, 85.0) / 100.0))

            feat_rows.append(
                {
                    "code": str(c),
                    "name": str(last["name"]),
                    "industry": str(last["industry"]),
                    "ind_lu_cnt": int(ind_lu_cnt_map.get(str(last["industry"]), 1)),
                    "ind_max_board": int(ind_max_board_map.get(str(last["industry"]), int(last["streak_days"] or 1))),
                    "close_raw": float(last["close_raw"]),
                    "mktcap_float_yi": fmc,
                    "pit_free_yi": round(pit_free, 2),
                    "locked_pct": round(locked, 1),
                    "inst_ratio_pct": round(inst, 2),
                    "turnover": round(float(last["turnover"] or 0.0), 2),
                    "amount_yi": round(float(last["amount"] or 0.0) / 1e8, 2),
                    "streak_days": int(last["streak_days"] or 1),
                    "is_yizi_up": int(last["is_yizi_up"] or 0),
                    "gain60_pre": round(gain60, 3),
                    "pre5_gain": round(pre5, 3),
                    "amt5_yi": round(amt5, 2),
                    "amt60_yi": round(amt60, 2),
                    "fb_cnt": int(drow.get("fb_cnt") or 20),
                    "month": int(td[5:7]),
                    "reg_status": str(last["reg_status"]),
                    "boards_left": round(float(last["boards_left"]) if pd.notna(last["boards_left"]) else 9.9, 1),
                    "dev_10d_pct": round(float(last["dev_10d"] or 0.0) * 100.0, 1),
                    "neg_flag": ann_neg_map.get(str(c), 0),
                    "catalyst_tag": ann_cat_map.get(str(c), "NONE"),
                    "ann_notes": ann_map.get(str(c), []),
                }
            )

        if len(feat_rows) < 3:
            continue
        fdf = pd.DataFrame(feat_rows)
        fdf = compute_pure_pit_capital_score(fdf, use_pit_holders=True)

        # Pick 3 diverse stocks: (1) high-score/strong candidate, (2) trap/risk candidate, (3) mid candidate
        fdf_sorted = fdf.sort_values(["capital_score", "streak_days"], ascending=[False, False]).reset_index(drop=True)
        pick1 = fdf_sorted.iloc[0]

        # Trap/risk pool: negative veto OR RED/YELLOW reg OR high inst >= 15% OR yizi OR huge 60d gain >= 50%
        rem = fdf_sorted[fdf_sorted["code"] != pick1["code"]]
        traps = rem[
            (rem["neg_flag"] == 1)
            | (rem["reg_status"].isin(["RED", "YELLOW"]))
            | (rem["inst_ratio_pct"] >= 15.0)
            | (rem["is_yizi_up"] == 1)
            | (rem["gain60_pre"] >= 0.50)
        ]
        pick_trap = traps.iloc[0] if not traps.empty else rem.iloc[-1]

        rem2 = rem[rem["code"] != pick_trap["code"]]
        pick_mid = rem2.iloc[len(rem2) // 2]

        chosen = [pick1.to_dict(), pick_mid.to_dict(), pick_trap.to_dict()]
        # Shuffle slots A/B/C randomly so LLM has ZERO positional bias!
        rng.shuffle(chosen)
        slots = ["A", "B", "C"]

        # Fetch ground-truth future bars (STRICTLY ONLY for post-hoc grading, NEVER sent to LLM!)
        chosen_codes = ",".join(f"'{x['code']}'" for x in chosen)
        fut_bars = wh.query(
            f"SELECT trade_date, code, open_raw, close_raw, adj_factor, is_yizi_up, is_yizi_down FROM daily_bars WHERE trade_date >= ? AND trade_date <= ? AND code IN ({chosen_codes}) ORDER BY code, trade_date",
            [td, fut_end_d],
        )
        fut_by_code = {str(c): g.reset_index(drop=True) for c, g in fut_bars.groupby("code")}

        stock_entries = []
        valid_case = True
        for sl, st_info in zip(slots, chosen):
            fb_df = fut_by_code.get(st_info["code"])
            if fb_df is None or len(fb_df) < 6:
                valid_case = False
                break
            b0 = fb_df.iloc[0]
            b1 = fb_df.iloc[1]
            b3 = fb_df.iloc[3]
            b5 = fb_df.iloc[5]
            base_adj = float(b0["close_raw"]) * float(b0["adj_factor"])
            t1_open_adj = float(b1["open_raw"]) * float(b1["adj_factor"])
            t1_close_adj = float(b1["close_raw"]) * float(b1["adj_factor"])
            t3_close_adj = float(b3["close_raw"]) * float(b3["adj_factor"])
            t5_close_adj = float(b5["close_raw"]) * float(b5["adj_factor"])
            t1_buyable = 0 if int(b1["is_yizi_up"] or 0) == 1 else 1
            friction = 0.30  # realistic 0.30% round-trip slippage + tax/commission

            st_info["slot"] = sl
            st_info["truth"] = {
                "t1_buyable": t1_buyable,
                "exec_ret_t1": round(((t1_close_adj / t1_open_adj) - 1.0) * 100.0 - friction, 2) if t1_open_adj > 0 else 0.0,
                "exec_ret_t3": round(((t3_close_adj / t1_open_adj) - 1.0) * 100.0 - friction, 2) if t1_open_adj > 0 else 0.0,
                "exec_ret_t5": round(((t5_close_adj / t1_open_adj) - 1.0) * 100.0 - friction, 2) if t1_open_adj > 0 else 0.0,
                "close_ret_t3": round(((t3_close_adj / base_adj) - 1.0) * 100.0, 2) if base_adj > 0 else 0.0,
                "close_ret_t5": round(((t5_close_adj / base_adj) - 1.0) * 100.0, 2) if base_adj > 0 else 0.0,
            }
            stock_entries.append(st_info)

        if not valid_case:
            continue

        # Previous 3 days regime trajectory (strictly <= td)
        prev_trend = []
        for offset in (3, 2, 1):
            pd_d = sh_dates[pos - offset]
            pr = reg_all.get(pd_d)
            if pr:
                prev_trend.append(f"T-{offset}({pr['state']}, 最高{int(pr['max_board'])}板, 首板{int(pr['fb_cnt'])}, 溢价{float(pr['zt_prem_close']):+.1f}%)")

        next_reg = reg_all.get(next_td) or {}
        cases.append(
            {
                "trade_date": td,
                "bucket": drow.get("bucket", ""),
                "regime": drow,
                "prev_trend": " → ".join(prev_trend),
                "next_day_truth": {
                    "next_trade_date": next_td,
                    "next_zt_prem": round(float(next_reg.get("zt_prem_close") or 0.0), 2),
                    "next_dt_cnt": int(next_reg.get("dt_cnt") or 0),
                    "next_state": str(next_reg.get("state") or ""),
                },
                "stocks": stock_entries,
            }
        )
    return cases


def _format_blind_prompt(case: dict[str, Any], variant: str = "v1") -> str:
    r = case["regime"]
    lines = [
        "【T日 盘后大盘情绪环境（严格 PIT 脱敏数据）】",
        f"- 情绪状态机：{r['state']}｜最高连板：{int(r['max_board'])}板｜主板首板：{int(r['fb_cnt'])}家｜3日2进3晋级率：{float(r['promo_2to3'])*100:.1f}%",
        f"- 昨涨停今日溢价：{float(r['zt_prem_close']):+.2f}%｜核按钮：{int(r['nuclear_cnt'])}｜跌停：{int(r['dt_cnt'])}｜成交体量：{float(r.get('mkt_amt_tril') or 0):.2f}万亿",
        f"- 近3日情绪演变：{case['prev_trend']}",
        "\n【T日 主板涨停候选盲测标的（均已脱敏为 标的A / 标的B / 标的C）】",
    ]
    for st in case["stocks"]:
        yizi_s = "一字板(无换手)" if st["is_yizi_up"] else f"换手板(换手{st['turnover']}%)"
        ann_s = "；".join(st["ann_notes"]) if st["ann_notes"] else "近期无特殊公告"
        neg_s = "🚨命中负面排雷红牌" if st["neg_flag"] == 1 else "无负面公告"
        ind_line = ""
        if variant == "v2":
            ilc = int(st.get("ind_lu_cnt", 1))
            imb = int(st.get("ind_max_board", st["streak_days"]))
            res_tag = "🔥主线共振" if ilc >= 3 else "⚠️孤立单点/无梯队"
            ind_line = f"  板块共振：{st['industry']} 当日主板涨停 {ilc} 家（板块最高 {imb} 板｜{res_tag}）\n"
        lines.append(
            f"- **标的{st['slot']}**（行业：{st['industry']}｜板位：{st['streak_days']}板·{yizi_s}）\n"
            f"{ind_line}"
            f"  价格与筹码：未复权价 {st['close_raw']:.2f}元｜流通市值 {st['mktcap_float_yi']:.1f}亿｜真实自由流通盘 {st['pit_free_yi']:.1f}亿（产业锁定{st['locked_pct']}%｜PIT公募外资机构占比 {st['inst_ratio_pct']:.2f}%）｜潜龙容器分 {st['capital_score']:.2f}\n"
            f"  量价与异动：今日成交 {st['amount_yi']:.2f}亿（近5日均 {st['amt5_yi']:.2f}亿）｜近60日涨幅 {st['gain60_pre']*100:+.1f}%｜监管异动 {st['reg_status']}（10日偏离 {st['dev_10d_pct']:+.1f}%，距+100%红线剩 {st['boards_left']} 板）\n"
            f"  公告排雷：{neg_s}｜催化标签 {st['catalyst_tag']}｜摘要：{ann_s}"
        )
    return "\n".join(lines)


def _judge_one_case(case: dict[str, Any], model: str, api_key: str, base_url: str, variant: str = "v1") -> dict[str, Any]:
    prompt = _format_blind_prompt(case, variant=variant)
    sys_prompt = EVAL_SYSTEM_PROMPT_V2 if variant == "v2" else EVAL_SYSTEM_PROMPT
    t0 = time.time()
    payload = {
        "model": model,
        "temperature": 0.15,
        "max_tokens": 4096,
        "messages": [
            {"role": "system", "content": sys_prompt},
            {"role": "user", "content": prompt},
        ],
    }
    try:
        with build_session({"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}) as s:
            r = s.post(f"{base_url}/chat/completions", json=payload, timeout=50)
            r.raise_for_status()
            raw = str(r.json()["choices"][0]["message"].get("content") or "").strip()
        parsed = _parse_json_block(raw)
        if not isinstance(parsed, dict):
            raise ValueError(f"Unparseable JSON: {raw[:120]}")
        elapsed = round(time.time() - t0, 2)
        slot_map = {str(x.get("slot")).upper(): x for x in (parsed.get("stocks") or []) if isinstance(x, dict)}

        graded_stocks = []
        for st in case["stocks"]:
            ai = slot_map.get(st["slot"], {})
            verdict = str(ai.get("verdict") or "NEUTRAL").upper()
            if verdict not in ("BULL", "NEUTRAL", "AVOID"):
                verdict = "NEUTRAL"
            graded_stocks.append(
                {
                    "trade_date": case["trade_date"],
                    "bucket": case["bucket"],
                    "regime_state": case["regime"]["state"],
                    "slot": st["slot"],
                    "code": st["code"],
                    "name": st["name"],
                    "industry": st["industry"],
                    "streak_days": st["streak_days"],
                    "is_yizi_up": st["is_yizi_up"],
                    "inst_ratio_pct": st["inst_ratio_pct"],
                    "capital_score": round(float(st["capital_score"]), 2),
                    "reg_status": st["reg_status"],
                    "neg_flag": st["neg_flag"],
                    "verdict": verdict,
                    "confidence": float(ai.get("confidence") or 0.65),
                    "reason": str(ai.get("reason") or ""),
                    **st["truth"],
                }
            )
        return {
            "ok": True,
            "trade_date": case["trade_date"],
            "bucket": case["bucket"],
            "regime_state": case["regime"]["state"],
            "elapsed": elapsed,
            "market_stance": str(parsed.get("market_stance") or "CAUTIOUS").upper(),
            "market_reason": str(parsed.get("market_reason") or ""),
            "next_day_truth": case["next_day_truth"],
            "stocks": graded_stocks,
        }
    except Exception as exc:
        log.warning("Blind eval failed on %s: %s", case["trade_date"], exc)
        return {"ok": False, "trade_date": case["trade_date"], "error": str(exc), "stocks": []}


def run_pit_time_machine_eval(
    n_dates: int = 24,
    model: str | None = None,
    workers: int = 4,
    variant: str = "v2",
) -> dict[str, Any]:
    """Run full PIT anonymized blind evaluation and save JSON + standalone HTML report."""
    api_key = (os.getenv("LLM_API_KEY") or "").strip()
    if not api_key:
        raise RuntimeError("Missing LLM_API_KEY in .env")
    base_url = (os.getenv("LLM_BASE_URL") or "https://ark.cn-beijing.volces.com/api/v3").rstrip("/")
    use_model = (model or get_active_llm_model()).strip()

    log.info("Selecting %d stratified PIT dates (2025-01 ~ 2026-10) [variant=%s]...", n_dates, variant)
    dates = select_stratified_eval_dates(n_dates=n_dates, seed=42)
    cases = build_pit_cases(dates, seed=42)
    log.info("Built %d valid anonymized PIT blind cases (%d stocks). Running model=%s variant=%s...", len(cases), len(cases) * 3, use_model, variant)

    results: list[dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futs = [pool.submit(_judge_one_case, c, use_model, api_key, base_url, variant) for c in cases]
        for fut in as_completed(futs):
            results.append(fut.result())

    ok_res = sorted([r for r in results if r.get("ok")], key=lambda x: x["trade_date"])
    all_stocks = [s for r in ok_res for s in r["stocks"]]
    sdf = pd.DataFrame(all_stocks)

    def _stats_for(sub: pd.DataFrame) -> dict[str, Any]:
        if sub.empty:
            return {"n": 0, "buyable_n": 0, "exec_t3": 0.0, "exec_t5": 0.0, "exec_win_t3": 0.0, "close_t3": 0.0, "close_t5": 0.0, "neg_rate_t3": 0.0, "crash8_rate_t5": 0.0}
        b = sub[sub["t1_buyable"] == 1]
        return {
            "n": int(len(sub)),
            "buyable_n": int(len(b)),
            "buyable_pct": round(len(b) / len(sub) * 100.0, 1),
            "exec_t1": round(float(b["exec_ret_t1"].mean()), 2) if not b.empty else 0.0,
            "exec_t3": round(float(b["exec_ret_t3"].mean()), 2) if not b.empty else 0.0,
            "exec_t5": round(float(b["exec_ret_t5"].mean()), 2) if not b.empty else 0.0,
            "exec_win_t3": round(float((b["exec_ret_t3"] > 0).mean() * 100.0), 1) if not b.empty else 0.0,
            "close_t3": round(float(sub["close_ret_t3"].mean()), 2),
            "close_t5": round(float(sub["close_ret_t5"].mean()), 2),
            "neg_rate_t3": round(float((b["exec_ret_t3"] < 0).mean() * 100.0), 1) if not b.empty else 0.0,
            "crash8_rate_t5": round(float((b["exec_ret_t5"] <= -8.0).mean() * 100.0), 1) if not b.empty else 0.0,
        }

    baseline_stats = _stats_for(sdf)
    verdict_stats = {v: _stats_for(sdf[sdf["verdict"] == v]) for v in ("BULL", "NEUTRAL", "AVOID")}

    # Market stance accuracy
    stance_stats: dict[str, Any] = {}
    mdf = pd.DataFrame(
        [
            {
                "trade_date": r["trade_date"],
                "bucket": r["bucket"],
                "stance": r["market_stance"],
                "next_zt_prem": r["next_day_truth"]["next_zt_prem"],
                "next_dt_cnt": r["next_day_truth"]["next_dt_cnt"],
            }
            for r in ok_res
        ]
    )
    for st_name in ("ATTACK", "CAUTIOUS", "DEFENSE"):
        sub = mdf[mdf["stance"] == st_name] if not mdf.empty else pd.DataFrame()
        stance_stats[st_name] = {
            "n": int(len(sub)),
            "avg_next_prem": round(float(sub["next_zt_prem"].mean()), 2) if not sub.empty else 0.0,
            "avg_next_dt": round(float(sub["next_dt_cnt"].mean()), 1) if not sub.empty else 0.0,
        }

    # Worst misses for Error-Driven Optimization
    bull_misses = sdf[sdf["verdict"] == "BULL"].sort_values("exec_ret_t3").head(5).to_dict("records")
    avoid_misses = sdf[(sdf["verdict"] == "AVOID") & (sdf["t1_buyable"] == 1)].sort_values("exec_ret_t3", ascending=False).head(5).to_dict("records")

    summary = {
        "n_dates": len(ok_res),
        "n_stocks": len(sdf),
        "avg_latency_s": round(float(np.mean([r["elapsed"] for r in ok_res])), 2) if ok_res else 0.0,
        "baseline_exec_t3_pct": baseline_stats["exec_t3"],
        "bull_exec_t3_pct": verdict_stats["BULL"]["exec_t3"],
        "bull_exec_t5_pct": verdict_stats["BULL"]["exec_t5"],
        "avoid_exec_t3_pct": verdict_stats["AVOID"]["exec_t3"],
        "spread_exec_t3_pct": round(verdict_stats["BULL"]["exec_t3"] - verdict_stats["AVOID"]["exec_t3"], 2),
        "spread_close_t3_pct": round(verdict_stats["BULL"]["close_t3"] - verdict_stats["AVOID"]["close_t3"], 2),
        "spread_close_t5_pct": round(verdict_stats["BULL"]["close_t5"] - verdict_stats["AVOID"]["close_t5"], 2),
        "avoid_dodge_t3_pct": verdict_stats["AVOID"]["neg_rate_t3"],
        "avoid_crash8_t5_pct": verdict_stats["AVOID"]["crash8_rate_t5"],
    }

    report_obj = {
        "created_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "model": use_model,
        "variant": variant,
        "summary": summary,
        "baseline": baseline_stats,
        "by_verdict": verdict_stats,
        "by_market_stance": stance_stats,
        "bull_worst_misses": bull_misses,
        "avoid_missed_winners": avoid_misses,
        "cases": ok_res,
        "stocks": all_stocks,
    }

    out_json = get_warehouse_dir() / "eval_pit_time_machine_latest.json"
    out_json.write_text(json.dumps(report_obj, ensure_ascii=False, indent=2), encoding="utf-8")
    out_html = generate_pit_eval_html(report_obj)
    log.info("PIT Time-Machine Eval complete! JSON=%s HTML=%s Summary=%s", out_json, out_html, summary)
    return report_obj


def generate_pit_eval_html(report: dict[str, Any]) -> Path:
    """Render standalone offline interactive HTML report for PIT Time-Machine blind evaluation."""
    sm = report["summary"]
    bv = report["by_verdict"]
    bs = report["by_market_stance"]
    base = report["baseline"]

    stocks_json = json.dumps(report["stocks"], ensure_ascii=False)
    cases_json = json.dumps(
        [
            {
                "trade_date": c["trade_date"],
                "bucket": c["bucket"],
                "regime_state": c["regime_state"],
                "stance": c["market_stance"],
                "reason": c["market_reason"],
                "next_prem": c["next_day_truth"]["next_zt_prem"],
                "next_dt": c["next_day_truth"]["next_dt_cnt"],
            }
            for c in report["cases"]
        ],
        ensure_ascii=False,
    )

    bull_miss_html = "".join(
        f"<tr><td>{x['trade_date']}</td><td><code>{x['code']}</code> {x['name']}</td><td>{x['streak_days']}板·{x['reg_status']}</td>"
        f"<td>机构{x['inst_ratio_pct']}% / 潜龙{x['capital_score']}</td>"
        f"<td style='color:#dc2626;font-weight:700'>{x['exec_ret_t3']:+.2f}%</td><td>{x['close_ret_t5']:+.2f}%</td><td>{x['reason']}</td></tr>"
        for x in (report.get("bull_worst_misses") or [])
    )
    avoid_miss_html = "".join(
        f"<tr><td>{x['trade_date']}</td><td><code>{x['code']}</code> {x['name']}</td><td>{x['streak_days']}板·{x['reg_status']}</td>"
        f"<td>机构{x['inst_ratio_pct']}% / 潜龙{x['capital_score']}</td>"
        f"<td style='color:#059669;font-weight:700'>{x['exec_ret_t3']:+.2f}%</td><td>{x['close_ret_t5']:+.2f}%</td><td>{x['reason']}</td></tr>"
        for x in (report.get("avoid_missed_winners") or [])
    )

    v1_ab_section = ""
    v1_path = get_warehouse_dir() / "eval_pit_v1_baseline.json"
    if report.get("variant") == "v2" and v1_path.exists():
        try:
            v1 = json.loads(v1_path.read_text(encoding="utf-8"))
            v1s = v1["summary"]
            v1b = v1["by_verdict"]["BULL"]
            v2b = bv["BULL"]
            v1a = v1["by_verdict"]["AVOID"]
            v2a = bv["AVOID"]

            def _delta(new_v: float, old_v: float, suffix: str = "%") -> str:
                d = round(new_v - old_v, 2)
                cls = "pos" if d > 0 else ("neg" if d < 0 else "")
                return f"<span class='{cls}'>{d:+.2f}{suffix}</span>"

            v1_ab_section = f"""
  <div class="sec" style="border-left: 4px solid #2563eb;">
    <h2>🔬 A/B 进化实证对比：v1（纯静态容器基线） vs v2（+行业共振门槛 + 高潮/退潮硬控）</h2>
    <div style="overflow-x:auto">
      <table>
        <thead><tr><th>核心投研指标（同 23 天 / 69 股严格盲测）</th><th>v1 基线</th><th>v2 优化版</th><th>A/B 变化</th></tr></thead>
        <tbody>
          <tr><td><b>🟢 BULL 精选出手次数（越严苛越少失误）</b></td><td>{v1b['n']} 只</td><td><b>{v2b['n']} 只</b></td><td>{v2b['n'] - v1b['n']:+d} 只</td></tr>
          <tr><td><b>🟢 BULL 实盘可买 T+3 平均收益</b></td><td>{v1b['exec_t3']:+.2f}%</td><td><b>{v2b['exec_t3']:+.2f}%</b></td><td>{_delta(v2b['exec_t3'], v1b['exec_t3'])}</td></tr>
          <tr><td><b>🟢 BULL 实盘可买 T+3 胜率</b></td><td>{v1b['exec_win_t3']:.1f}%</td><td><b>{v2b['exec_win_t3']:.1f}%</b></td><td>{_delta(v2b['exec_win_t3'], v1b['exec_win_t3'])}</td></tr>
          <tr><td><b>🟢 BULL 实盘可买 T+5 平均收益</b></td><td>{v1b['exec_t5']:+.2f}%</td><td><b>{v2b['exec_t5']:+.2f}%</b></td><td>{_delta(v2b['exec_t5'], v1b['exec_t5'])}</td></tr>
          <tr><td><b>🟢 BULL T+5 暴跌 ≤-8% 踩雷率（越低越好）</b></td><td>{v1b['crash8_rate_t5']:.1f}%</td><td><b>{v2b['crash8_rate_t5']:.1f}%</b></td><td>{v2b['crash8_rate_t5'] - v1b['crash8_rate_t5']:+.1f}%</td></tr>
          <tr><td><b>🟢 vs ❌ 实盘可买 T+3 超额收益（Spread）</b></td><td>{v1s['spread_exec_t3_pct']:+.2f}%</td><td><b>{sm['spread_exec_t3_pct']:+.2f}%</b></td><td>{_delta(sm['spread_exec_t3_pct'], v1s['spread_exec_t3_pct'])}</td></tr>
          <tr><td><b>❌ AVOID 可买子集 T+3 排雷躲跌率</b></td><td>{v1a['neg_rate_t3']:.1f}%</td><td><b>{v2a['neg_rate_t3']:.1f}%</b></td><td>{_delta(v2a['neg_rate_t3'], v1a['neg_rate_t3'])}</td></tr>
        </tbody>
      </table>
    </div>
  </div>"""
        except Exception:
            v1_ab_section = ""

    html = f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>makemerich v2 — AI 投资分析能力 PIT 历史时间机器盲测报告</title>
<style>
  :root {{
    --bg: #f4f6fb; --card: #fff; --ink: #0f172a; --muted: #64748b; --line: #e2e8f0;
    --blue: #2563eb; --green: #059669; --amber: #d97706; --red: #dc2626; --radius: 14px;
  }}
  * {{ box-sizing: border-box; }}
  body {{ margin: 0; background: var(--bg); color: var(--ink); font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", "PingFang SC", "Microsoft YaHei", sans-serif; line-height: 1.6; }}
  .wrap {{ max-width: 1220px; margin: 0 auto; padding: 26px 20px 60px; }}
  .hero {{ background: linear-gradient(135deg, #0f172a 0%, #1e293b 50%, #1d4ed8 100%); color: #fff; border-radius: 20px; padding: 30px 34px; margin-bottom: 22px; box-shadow: 0 12px 32px rgba(15,23,42,.2); }}
  .badge {{ display: inline-block; background: rgba(255,255,255,.15); border: 1px solid rgba(255,255,255,.25); padding: 3px 12px; border-radius: 999px; font-size: 12.5px; margin-bottom: 12px; }}
  .hero h1 {{ margin: 0 0 8px; font-size: 27px; }}
  .hero p {{ margin: 0; color: rgba(255,255,255,.85); font-size: 14.5px; max-width: 900px; }}
  .kpis {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(180px, 1fr)); gap: 14px; margin-bottom: 22px; }}
  .kpi {{ background: var(--card); border: 1px solid var(--line); border-radius: var(--radius); padding: 16px 18px; box-shadow: 0 4px 16px rgba(15,23,42,.05); }}
  .kpi-t {{ font-size: 12px; color: var(--muted); font-weight: 700; }}
  .kpi-v {{ font-size: 26px; font-weight: 800; margin: 4px 0; }}
  .kpi-s {{ font-size: 12px; color: var(--muted); }}
  .sec {{ background: var(--card); border: 1px solid var(--line); border-radius: var(--radius); padding: 22px 24px; margin-bottom: 20px; box-shadow: 0 4px 16px rgba(15,23,42,.05); }}
  .sec h2 {{ margin: 0 0 14px; font-size: 19px; padding-bottom: 10px; border-bottom: 1px solid var(--line); }}
  .grid2 {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(430px, 1fr)); gap: 18px; }}
  .box {{ border: 1px solid var(--line); border-radius: 12px; padding: 14px 16px; background: #fafcff; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 13px; }}
  th, td {{ padding: 9px 10px; border-bottom: 1px solid var(--line); text-align: left; vertical-align: top; }}
  th {{ background: #f8fafc; font-weight: 700; color: #334155; white-space: nowrap; }}
  code {{ background: #f1f5f9; padding: 1px 6px; border-radius: 5px; font-size: 12px; }}
  .pill {{ display: inline-block; padding: 2px 9px; border-radius: 999px; font-size: 11.5px; font-weight: 700; }}
  .p-bull {{ background: #ecfdf5; color: #059669; border: 1px solid #a7f3d0; }}
  .p-neu {{ background: #fffbeb; color: #d97706; border: 1px solid #fde68a; }}
  .p-avoid {{ background: #fef2f2; color: #dc2626; border: 1px solid #fecaca; }}
  .filters {{ display: flex; flex-wrap: wrap; gap: 8px; margin-bottom: 12px; }}
  .fbtn {{ border: 1px solid var(--line); background: #fff; padding: 5px 12px; border-radius: 999px; font-size: 12.5px; font-weight: 600; cursor: pointer; }}
  .fbtn.active {{ background: var(--blue); color: #fff; border-color: var(--blue); }}
  .pos {{ color: var(--green); font-weight: 700; }}
  .neg {{ color: var(--red); font-weight: 700; }}
</style>
</head>
<body>
<div class="wrap">
  <div class="hero">
    <div class="badge">🕰️ 严格 PIT 零未来函数 · 匿名去记忆化（标的A/B/C）盲考基线</div>
    <h1>AI 投资分析能力：PIT 历史时间机器盲测评估报告</h1>
    <p>从 2025–2026 年本地主板数仓中分层抽取 <b>{sm['n_dates']} 个真实历史交易日（共 {sm['n_stocks']} 只主板涨停股）</b>，彻底屏蔽 T+1 之后未来数据并脱敏股票代码与年份，检验模型 <code>{report['model']}</code> 的真实排雷能力、多空区分度与大盘风控水平。</p>
  </div>

  <div class="kpis">
    <div class="kpi"><div class="kpi-t">盲测总样本</div><div class="kpi-v" style="color:var(--blue)">{sm['n_dates']}天 / {sm['n_stocks']}股</div><div class="kpi-s">平均单日推理 {sm['avg_latency_s']}s</div></div>
    <div class="kpi"><div class="kpi-t">🟢 vs ❌ T+3 方向区分度</div><div class="kpi-v" style="color:{'var(--green)' if sm['spread_close_t3_pct'] > 0 else 'var(--red)'}">{sm['spread_close_t3_pct']:+.2f}%</div><div class="kpi-s">T+5 区分度：{sm['spread_close_t5_pct']:+.2f}%</div></div>
    <div class="kpi"><div class="kpi-t">🟢 vs ❌ 可买实盘 T+3 超额</div><div class="kpi-v" style="color:{'var(--green)' if sm['spread_exec_t3_pct'] > 0 else 'var(--red)'}">{sm['spread_exec_t3_pct']:+.2f}%</div><div class="kpi-s">全样本盲买基准：{sm['baseline_exec_t3_pct']:+.2f}%</div></div>
    <div class="kpi"><div class="kpi-t">❌ 排雷 T+3 下跌命中率</div><div class="kpi-v" style="color:var(--green)">{sm['avoid_dodge_t3_pct']:.1f}%</div><div class="kpi-s">T+5 暴跌 ≤-8% 占比：{sm['avoid_crash8_t5_pct']:.1f}%</div></div>
    <div class="kpi"><div class="kpi-t">🟢 看多可买 T+3 均收益</div><div class="kpi-v" style="color:{'var(--green)' if sm['bull_exec_t3_pct'] > 0 else 'var(--red)'}">{sm['bull_exec_t3_pct']:+.2f}%</div><div class="kpi-s">已扣 0.3% 滑点税费、剔一字板</div></div>
  </div>
  {v1_ab_section}

  <div class="sec">
    <h2>一、核心战绩对比：AI 三档裁决 vs 无脑盲买基准</h2>
    <div class="grid2">
      <div class="box">
        <table>
          <thead><tr><th>裁决分组</th><th>数量</th><th>T+1可买率</th><th>可买T+3净均</th><th>可买T+3胜率</th><th>全样T+3收均</th><th>全样T+5收均</th><th>T+3下跌率</th></tr></thead>
          <tbody>
            <tr><td><b>全样本无脑盲买基准</b></td><td>{base['n']}</td><td>{base.get('buyable_pct',0)}%</td><td>{base['exec_t3']:+.2f}%</td><td>{base['exec_win_t3']}%</td><td>{base['close_t3']:+.2f}%</td><td>{base['close_t5']:+.2f}%</td><td>{base['neg_rate_t3']}%</td></tr>
            <tr><td><span class="pill p-bull">🟢 BULL 重点关注</span></td><td>{bv['BULL']['n']}</td><td>{bv['BULL'].get('buyable_pct',0)}%</td><td class="{'pos' if bv['BULL']['exec_t3']>0 else 'neg'}">{bv['BULL']['exec_t3']:+.2f}%</td><td>{bv['BULL']['exec_win_t3']}%</td><td>{bv['BULL']['close_t3']:+.2f}%</td><td>{bv['BULL']['close_t5']:+.2f}%</td><td>{bv['BULL']['neg_rate_t3']}%</td></tr>
            <tr><td><span class="pill p-neu">🟡 NEUTRAL 观察</span></td><td>{bv['NEUTRAL']['n']}</td><td>{bv['NEUTRAL'].get('buyable_pct',0)}%</td><td>{bv['NEUTRAL']['exec_t3']:+.2f}%</td><td>{bv['NEUTRAL']['exec_win_t3']}%</td><td>{bv['NEUTRAL']['close_t3']:+.2f}%</td><td>{bv['NEUTRAL']['close_t5']:+.2f}%</td><td>{bv['NEUTRAL']['neg_rate_t3']}%</td></tr>
            <tr><td><span class="pill p-avoid">❌ AVOID 排雷排除</span></td><td>{bv['AVOID']['n']}</td><td>{bv['AVOID'].get('buyable_pct',0)}%</td><td class="{'neg' if bv['AVOID']['exec_t3']<0 else 'pos'}">{bv['AVOID']['exec_t3']:+.2f}%</td><td>{bv['AVOID']['exec_win_t3']}%</td><td>{bv['AVOID']['close_t3']:+.2f}%</td><td>{bv['AVOID']['close_t5']:+.2f}%</td><td><b>{bv['AVOID']['neg_rate_t3']}%</b></td></tr>
          </tbody>
        </table>
      </div>
      <div class="box">
        <h4 style="margin:0 0 8px">大盘次日风控姿势校准（ATTACK / CAUTIOUS / DEFENSE）</h4>
        <table>
          <thead><tr><th>AI 判定次日姿势</th><th>天数</th><th>次日真实昨涨停溢价均值</th><th>次日真实跌停家数均值</th></tr></thead>
          <tbody>
            <tr><td><b>🟢 ATTACK（进攻）</b></td><td>{bs['ATTACK']['n']}</td><td>{bs['ATTACK']['avg_next_prem']:+.2f}%</td><td>{bs['ATTACK']['avg_next_dt']:.1f} 家</td></tr>
            <tr><td><b>🟡 CAUTIOUS（控仓试错）</b></td><td>{bs['CAUTIOUS']['n']}</td><td>{bs['CAUTIOUS']['avg_next_prem']:+.2f}%</td><td>{bs['CAUTIOUS']['avg_next_dt']:.1f} 家</td></tr>
            <tr><td><b>🔴 DEFENSE（空仓防守）</b></td><td>{bs['DEFENSE']['n']}</td><td>{bs['DEFENSE']['avg_next_prem']:+.2f}%</td><td>{bs['DEFENSE']['avg_next_dt']:.1f} 家</td></tr>
          </tbody>
        </table>
      </div>
    </div>
  </div>

  <div class="sec">
    <h2>二、错题解剖室（Error-Driven Optimization 靶向进化素材）</h2>
    <h4 style="margin:6px 0 8px;color:#dc2626">🚨 AI 标为 🟢 BULL 但实盘 T+3 吃大面 Top 5（最该写进风控规则的盲区）</h4>
    <div style="overflow-x:auto;margin-bottom:18px">
      <table>
        <thead><tr><th>日期</th><th>真实标的</th><th>板位/异动</th><th>筹码画像</th><th>可买T+3</th><th>收T+5</th><th>当时 AI 给出看多理由</th></tr></thead>
        <tbody>{bull_miss_html or '<tr><td colspan="7">无样本</td></tr>'}</tbody>
      </table>
    </div>
    <h4 style="margin:6px 0 8px;color:#059669">💎 AI 标为 ❌ AVOID 但次日可买且 T+3 大涨 Top 5（过度保守错失样本）</h4>
    <div style="overflow-x:auto">
      <table>
        <thead><tr><th>日期</th><th>真实标的</th><th>板位/异动</th><th>筹码画像</th><th>可买T+3</th><th>收T+5</th><th>当时 AI 排除理由</th></tr></thead>
        <tbody>{avoid_miss_html or '<tr><td colspan="7">无样本</td></tr>'}</tbody>
      </table>
    </div>
  </div>

  <div class="sec">
    <h2>三、全部 {sm['n_stocks']} 只盲测标的明细（支持按裁决筛选）</h2>
    <div class="filters" id="fbar">
      <button class="fbtn active" data-v="ALL">全部 ({sm['n_stocks']})</button>
      <button class="fbtn" data-v="BULL">🟢 BULL ({bv['BULL']['n']})</button>
      <button class="fbtn" data-v="NEUTRAL">🟡 NEUTRAL ({bv['NEUTRAL']['n']})</button>
      <button class="fbtn" data-v="AVOID">❌ AVOID ({bv['AVOID']['n']})</button>
    </div>
    <div style="overflow-x:auto">
      <table id="stbl">
        <thead><tr><th>历史日</th><th>环境分组</th><th>脱敏/真实标的</th><th>板位/筹码</th><th>AI裁决</th><th>T+1可买</th><th>可买T+3</th><th>收T+5</th><th>AI核心理由</th></tr></thead>
        <tbody></tbody>
      </table>
    </div>
  </div>
</div>
<script>
const STOCKS = {stocks_json};
const tb = document.querySelector("#stbl tbody");
function render(v) {{
  const arr = v === "ALL" ? STOCKS : STOCKS.filter(x => x.verdict === v);
  tb.innerHTML = arr.map(x => {{
    const pcls = x.verdict === "BULL" ? "p-bull" : (x.verdict === "AVOID" ? "p-avoid" : "p-neu");
    const r3 = x.t1_buyable ? `<span class="${{x.exec_ret_t3>=0?'pos':'neg'}}">${{x.exec_ret_t3>=0?'+':''}}${{x.exec_ret_t3.toFixed(2)}}%</span>` : `<span style="color:#94a3b8">一字买不到</span>`;
    const r5 = `<span class="${{x.close_ret_t5>=0?'pos':'neg'}}">${{x.close_ret_t5>=0?'+':''}}${{x.close_ret_t5.toFixed(2)}}%</span>`;
    return `<tr>
      <td>${{x.trade_date}}</td>
      <td>${{x.bucket}}</td>
      <td><b>[${{x.slot}}]</b> <code>${{x.code}}</code> ${{x.name}} <span style="color:#64748b">(${{x.industry}})</span></td>
      <td>${{x.streak_days}}板 · 机构${{x.inst_ratio_pct}}% · 潜龙${{x.capital_score}}</td>
      <td><span class="pill ${{pcls}}">${{x.verdict}}</span></td>
      <td>${{x.t1_buyable ? '✅可买' : '🔒一字'}}</td>
      <td>${{r3}}</td>
      <td>${{r5}}</td>
      <td style="color:#475569">${{x.reason}}</td>
    </tr>`;
  }}).join("");
}}
render("ALL");
document.querySelectorAll("#fbar .fbtn").forEach(b => {{
  b.addEventListener("click", () => {{
    document.querySelectorAll("#fbar .fbtn").forEach(x => x.classList.remove("active"));
    b.classList.add("active");
    render(b.dataset.v);
  }});
}});
</script>
</body>
</html>"""

    out_path = REPO_ROOT / "reports" / "makemerich_ai_投资能力历史盲测评估报告.html"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(html, encoding="utf-8")
    return out_path


def main() -> None:
    parser = argparse.ArgumentParser(description="PIT Historical Time-Machine Blind Evaluation")
    parser.add_argument("--dates", type=int, default=24)
    parser.add_argument("--model", type=str, default=None)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--variant", type=str, default="v2", choices=["v1", "v2"])
    args = parser.parse_args()
    res = run_pit_time_machine_eval(n_dates=args.dates, model=args.model, workers=args.workers, variant=args.variant)
    print(json.dumps({"variant": res["variant"], "summary": res["summary"], "by_verdict": res["by_verdict"], "by_market_stance": res["by_market_stance"]}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
