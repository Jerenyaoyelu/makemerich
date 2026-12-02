from __future__ import annotations

from datetime import datetime
import re
from typing import Any

import pandas as pd

from src.bot.memory_manager import _call_economy_llm, _parse_json_block
from src.infra.calendar import normalize_code
from src.infra.logger import get_logger
from src.infra.storage import DuckDBWarehouse, OpsDB

log = get_logger("bot.prediction_tracker")

VALID_VERDICTS = ("BULL", "NEUTRAL", "AVOID")


def record_predictions_from_turn(
    chat_id: str,
    user_text: str,
    assistant_reply: str,
    model: str = "",
    ops: OpsDB | None = None,
) -> int:
    """Extract explicit stock verdicts (BULL/NEUTRAL/AVOID) from an AI reply and store in bot_predictions."""
    if not assistant_reply or len(assistant_reply.strip()) < 40:
        return 0
    # Quick heuristic: only invoke economy extractor when reply mentions a 6-digit stock code or explicit verdict markers
    if not (re.search(r"\b[036]\d{5}\b", assistant_reply) or any(k in assistant_reply for k in ("🟢", "🟡", "❌", "不能进", "直接排除", "重点盯盘", "轻仓试错"))):
        return 0

    ops = ops or OpsDB()
    wh = DuckDBWarehouse()

    sys_p = """你是金融预测提取器。请从 AI 投研助理的回复中，提取它对**具体 A 股个股**给出的明确交易裁决。
只提取有明确 6 位股票代码且有清晰新开仓/择股倾向的标的；如果只是泛泛科普、没给明确个股倾向、或**仅是针对用户已有持仓的仓位再平衡/降仓管理建议**（并非看空该股票本身），返回 {"predictions": []}。
裁决映射规则：
- `BULL`：明确看多、重点关注、🟢 重点盯盘、或推荐低吸/博弈首选；
- `NEUTRAL`：🟡 有条件轻仓试错、仅观察、观望等待；
- `AVOID`：❌ 不能进、直接排除、红牌否决、有严重风险不碰。

严格输出 JSON（不要多余文字）：
{"predictions": [{"code": "6位代码", "name": "简称", "verdict": "BULL|NEUTRAL|AVOID", "confidence": 0.75, "rationale": "一句核心理由(<=50字)"}]}"""

    user_p = f"【用户问题】\n{user_text[:400]}\n\n【AI 助理回复】\n{assistant_reply[:2400]}"
    raw = _call_economy_llm(sys_p, user_p, max_tokens=500)
    parsed = _parse_json_block(raw)
    if not isinstance(parsed, dict) or not isinstance(parsed.get("predictions"), list):
        return 0

    now_dt = datetime.now()
    today_ymd = now_dt.strftime("%Y-%m-%d")
    reg = ops.query_df("SELECT MAX(trade_date) AS d FROM regime_history")
    latest_closed = str(reg["d"].iloc[0]) if not reg.empty and pd.notna(reg["d"].iloc[0]) else today_ymd
    # During real A-share trading day (>=09:25, holiday-safe!), record pred_date as TODAY rather than previous trading day!
    is_trading_day = now_dt.weekday() < 5
    if is_trading_day:
        try:
            from src.bot.live_guardian import is_today_a_share_trading_day

            is_trading_day = bool(is_today_a_share_trading_day(now_dt))
        except Exception:
            pass
    is_intraday_pred = is_trading_day and now_dt.strftime("%H:%M") >= "09:25"
    if is_intraday_pred:
        pred_date = today_ymd
    else:
        pred_date = latest_closed
    now_s = now_dt.strftime("%Y-%m-%d %H:%M:%S")

    # Pre-fetch live quote prices during intraday so base_price reflects real quote at prediction time (not T-1 close!)
    cand_items = [it for it in parsed["predictions"][:5] if isinstance(it, dict)]
    cand_codes = [normalize_code(str(it.get("code") or "")) for it in cand_items]
    cand_codes = [c for c in cand_codes if re.match(r"^\d{6}$", c)]
    live_px_map: dict[str, tuple[float, str]] = {}
    if is_intraday_pred and latest_closed < today_ymd and cand_codes:
        try:
            from src.collectors.auction_quote import fetch_auction_batch

            qdf = fetch_auction_batch(cand_codes)
            if not qdf.empty and "code" in qdf.columns:
                for _, qr in qdf.iterrows():
                    qc = normalize_code(str(qr["code"]))
                    qpx = float(qr.get("last_px") or 0.0)
                    qnm = str(qr.get("name") or "").strip()
                    if qpx > 0:
                        live_px_map[qc] = (qpx, qnm)
        except Exception as exc:
            log.warning("Live price fetch for prediction base_price failed: %s", exc)

    saved = 0
    for item in cand_items:
        code = normalize_code(str(item.get("code") or ""))
        verdict = str(item.get("verdict") or "").upper()
        if not re.match(r"^\d{6}$", code) or verdict not in VALID_VERDICTS:
            continue
        name = str(item.get("name") or "").strip()[:20]
        conf = min(1.0, max(0.3, float(item.get("confidence") or 0.65)))
        rationale = str(item.get("rationale") or "").strip()[:120]

        # Dedup same (pred_date, code) to avoid spamming duplicates on multi-turn follow-ups
        dup = ops.query_df(
            "SELECT pred_id FROM bot_predictions WHERE pred_date = ? AND code = ? LIMIT 1",
            (pred_date, code),
        )
        base_px = 0.0
        if code in live_px_map:
            base_px, live_nm = live_px_map[code]
            if not name and live_nm:
                name = live_nm[:20]
        if base_px <= 0 and wh.has_table("daily_bars"):
            b = wh.query("SELECT close_raw, name FROM daily_bars WHERE code = ? AND trade_date <= ? ORDER BY trade_date DESC LIMIT 1", [code, pred_date])
            if not b.empty:
                base_px = float(b["close_raw"].iloc[0] or 0.0)
                if not name:
                    name = str(b["name"].iloc[0] or "")

        if not dup.empty:
            if base_px > 0:
                ops.execute(
                    "UPDATE bot_predictions SET verdict=?, confidence=?, base_price=?, rationale=?, model=?, created_at=? WHERE pred_id=?",
                    (verdict, conf, base_px, rationale, model, now_s, int(dup["pred_id"].iloc[0])),
                )
            else:
                ops.execute(
                    "UPDATE bot_predictions SET verdict=?, confidence=?, rationale=?, model=?, created_at=? WHERE pred_id=?",
                    (verdict, conf, rationale, model, now_s, int(dup["pred_id"].iloc[0])),
                )
        else:
            ops.execute(
                """
                INSERT INTO bot_predictions (chat_id, pred_date, code, name, verdict, confidence, base_price, rationale, model, created_at)
                VALUES (?,?,?,?,?,?,?,?,?,?)
                """,
                (chat_id or "", pred_date, code, name, verdict, conf, base_px, rationale, model, now_s),
            )
            saved += 1

    if saved > 0:
        log.info("Recorded %d live AI stock prediction(s) for pred_date=%s", saved, pred_date)
    return saved


def grade_pending_predictions(ops: OpsDB | None = None) -> dict[str, int]:
    """Auto-grade T+1 / T+3 / T+5 real returns for recorded bot_predictions using local daily_bars."""
    ops = ops or OpsDB()
    wh = DuckDBWarehouse()
    if not wh.has_table("daily_bars"):
        return {"graded": 0, "pending": 0}

    pending = ops.query_df("SELECT * FROM bot_predictions WHERE ret_t5 IS NULL ORDER BY pred_date ASC")
    if pending.empty:
        return {"graded": 0, "pending": 0}

    now_s = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    graded_cnt = 0

    for _, r in pending.iterrows():
        pid = int(r["pred_id"])
        code = str(r["code"])
        pred_date = str(r["pred_date"])

        bars = wh.query(
            """
            SELECT trade_date, open_raw, close_raw, adj_factor, is_yizi_up
            FROM daily_bars
            WHERE code = ? AND trade_date >= ?
            ORDER BY trade_date ASC
            LIMIT 7
            """,
            [code, pred_date],
        )
        if bars.empty:
            continue

        base_rows = bars[bars["trade_date"] == pred_date]
        fut = bars[bars["trade_date"] > pred_date].reset_index(drop=True)
        if fut.empty:
            continue

        recorded_base_px = float(r["base_price"] or 0.0)
        ref_af = float(base_rows["adj_factor"].iloc[0]) if not base_rows.empty else float(fut["adj_factor"].iloc[0])
        if recorded_base_px > 0:
            base_adj = recorded_base_px * ref_af
        elif not base_rows.empty:
            base_adj = float(base_rows["close_raw"].iloc[0]) * ref_af
        else:
            base_adj = 0.0
        t1 = fut.iloc[0]
        t1_buyable = 0 if int(t1["is_yizi_up"] or 0) == 1 else 1
        t1_open_adj = float(t1["open_raw"]) * float(t1["adj_factor"])
        t1_close_adj = float(t1["close_raw"]) * float(t1["adj_factor"])

        ret_t1 = round(((t1_close_adj / t1_open_adj) - 1.0) * 100.0, 2) if t1_open_adj > 0 else None
        ret_t3 = None
        close_ret_t3 = None
        ret_t5 = None
        close_ret_t5 = None

        if len(fut) >= 3:
            t3 = fut.iloc[2]
            t3_close_adj = float(t3["close_raw"]) * float(t3["adj_factor"])
            if t1_open_adj > 0:
                ret_t3 = round(((t3_close_adj / t1_open_adj) - 1.0) * 100.0, 2)
            if base_adj > 0:
                close_ret_t3 = round(((t3_close_adj / base_adj) - 1.0) * 100.0, 2)

        if len(fut) >= 5:
            t5 = fut.iloc[4]
            t5_close_adj = float(t5["close_raw"]) * float(t5["adj_factor"])
            if t1_open_adj > 0:
                ret_t5 = round(((t5_close_adj / t1_open_adj) - 1.0) * 100.0, 2)
            if base_adj > 0:
                close_ret_t5 = round(((t5_close_adj / base_adj) - 1.0) * 100.0, 2)

        ops.execute(
            """
            UPDATE bot_predictions
            SET t1_buyable=?, ret_t1=?, ret_t3=?, ret_t5=?, close_ret_t3=?, close_ret_t5=?, graded_at=?
            WHERE pred_id=?
            """,
            (t1_buyable, ret_t1, ret_t3, ret_t5, close_ret_t3, close_ret_t5, now_s, pid),
        )
        graded_cnt += 1

    rem = ops.query_df("SELECT COUNT(*) AS n FROM bot_predictions WHERE ret_t5 IS NULL")
    rem_n = int(rem["n"].iloc[0]) if not rem.empty else 0
    if graded_cnt > 0:
        log.info("Auto-graded %d live bot predictions (%d still awaiting T+5)", graded_cnt, rem_n)
    return {"graded": graded_cnt, "pending": rem_n}


def format_prediction_scorecard_markdown(ops: OpsDB | None = None) -> str:
    """Format live AI prediction calibration scorecard for Feishu & Web."""
    ops = ops or OpsDB()
    df = ops.query_df("SELECT * FROM bot_predictions ORDER BY pred_date DESC, pred_id DESC LIMIT 200")
    if df.empty:
        return "【AI 实盘预测战绩榜】暂无已记录的实盘个股裁决（下周开始你在飞书问个股时，系统将自动登记并在 T+1/T+3/T+5 盘后自动核对真实涨跌幅）。"

    graded3 = df[df["ret_t3"].notna()]
    lines = [f"**📈 AI 实盘前瞻预测自动对账榜**（累计登记 `{len(df)}` 条｜已满 T+3 对账 `{len(graded3)}` 条）："]
    if not graded3.empty:
        for v_code, v_cn in (("BULL", "🟢 看多关注"), ("NEUTRAL", "🟡 观察试错"), ("AVOID", "❌ 排雷规避")):
            sub = graded3[graded3["verdict"] == v_code]
            if sub.empty:
                continue
            buyable_sub = sub[sub["t1_buyable"] == 1]
            exec_mean = float(buyable_sub["ret_t3"].mean()) if not buyable_sub.empty else float(sub["ret_t3"].mean())
            win_pct = float((buyable_sub["ret_t3"] > 0).mean() * 100.0) if not buyable_sub.empty else 0.0
            dodge_pct = float((sub["close_ret_t3"] < 0).mean() * 100.0) if v_code == "AVOID" and sub["close_ret_t3"].notna().any() else None
            extra = f"｜排雷躲跌率 **{dodge_pct:.0f}%**" if dodge_pct is not None else f"｜T+3胜率 **{win_pct:.0f}%**"
            lines.append(f"- **{v_cn}**（`{len(sub)}`笔）：可买T+3均收益 **`{exec_mean:+.2f}%`**{extra}")
    else:
        lines.append("- *（新登记的预测尚在等待 T+1 / T+3 收盘后由盘后任务自动算分）*")

    lines.append("\n**最近登记记录（前 5 条）**：")
    v_icon = {"BULL": "🟢", "NEUTRAL": "🟡", "AVOID": "❌"}
    for _, r in df.head(5).iterrows():
        t3_s = f"T+3 `{float(r['ret_t3']):+.1f}%`" if pd.notna(r["ret_t3"]) else "待收盘对账"
        lines.append(f"- [{r['pred_date']}] {v_icon.get(r['verdict'], '')} `{r['code']}` {r['name']}（{t3_s}）— {r['rationale']}")
    return "\n".join(lines)
