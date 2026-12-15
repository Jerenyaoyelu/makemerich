from __future__ import annotations

from datetime import datetime
import re
from typing import Any
import unicodedata

import pandas as pd

from src.bot.memory_manager import _call_economy_llm, _parse_json_block
from src.infra.calendar import normalize_code
from src.infra.logger import get_logger
from src.infra.storage import DuckDBWarehouse, OpsDB

log = get_logger("bot.prediction_tracker")

VALID_VERDICTS = ("BULL", "NEUTRAL", "AVOID")


def _norm_stock_name(s: str) -> str:
    # NFKC unifies full-width letters (京东方Ａ -> 京东方A) so half/full-width suffix stocks match cleanly
    norm = unicodedata.normalize("NFKC", str(s or ""))
    return re.sub(r"[\s\*]", "", norm).upper().replace("ST", "")


def _validate_and_fix_code_name(
    code: str,
    name: str,
    code_to_name: dict[str, str],
    name_to_code: dict[str, str],
) -> tuple[str, str] | None:
    """Strictly verify extracted (code, name) against authoritative A-share directory.
    Prevents economy LLM from hallucinating wrong 6-digit codes (e.g. 002543 for 楚天龙 003040)!
    """
    c = normalize_code(code) if code else ""
    nm = (name or "").strip()[:20]
    actual_nm = code_to_name.get(c, "") if re.match(r"^\d{6}$", c) else ""

    if actual_nm:
        if not nm:
            return c, actual_nm[:20]
        n1, n2 = _norm_stock_name(nm), _norm_stock_name(actual_nm)
        if n1 == n2 or (len(n1) >= 2 and (n1 in n2 or n2 in n1)):
            return c, actual_nm[:20]
        # Mismatch! Try resolving true code by name
        fixed_c = name_to_code.get(nm) or name_to_code.get(n1)
        if fixed_c and fixed_c in code_to_name:
            log.warning(
                "Prediction code/name mismatch auto-corrected: (%s, %s) -> (%s, %s)",
                c,
                nm,
                fixed_c,
                code_to_name[fixed_c],
            )
            return fixed_c, code_to_name[fixed_c][:20]
        log.warning("Rejected mismatched prediction (%s=%s vs extracted name=%s)", c, actual_nm, nm)
        return None

    # Code not found in directory -> try resolving by exact name
    if nm:
        fixed_c = name_to_code.get(nm) or name_to_code.get(_norm_stock_name(nm))
        if fixed_c and fixed_c in code_to_name:
            return fixed_c, code_to_name[fixed_c][:20]
    return None


def record_predictions_from_turn(
    chat_id: str,
    user_text: str,
    assistant_reply: str,
    model: str = "",
    ops: OpsDB | None = None,
    tool_codes: list[str] | None = None,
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

    code_hint_s = f"\n\n【本轮工具已核验股票代码参考（严禁臆造代码）】\n{', '.join(tool_codes[:12])}" if tool_codes else ""
    user_p = f"【用户问题】\n{user_text[:400]}{code_hint_s}\n\n【AI 助理回复】\n{assistant_reply[:2400]}"
    raw = _call_economy_llm(sys_p, user_p, max_tokens=500, disable_thinking=True)
    parsed = _parse_json_block(raw)
    if not isinstance(parsed, dict) or not isinstance(parsed.get("predictions"), list):
        return 0

    # Load authoritative code <-> name directory to prevent hallucinated stock codes
    code_to_name: dict[str, str] = {}
    name_to_code: dict[str, str] = {}
    try:
        from src.bot.quant_tools import _load_stock_meta_cache

        raw_name_map, _ = _load_stock_meta_cache()
        for nm_k, c_v in raw_name_map.items():
            c_norm = normalize_code(str(c_v))
            nm_s = str(nm_k).strip()
            if re.match(r"^\d{6}$", c_norm) and nm_s:
                if c_norm not in code_to_name:
                    code_to_name[c_norm] = nm_s
                name_to_code[nm_s] = c_norm
                name_to_code[_norm_stock_name(nm_s)] = c_norm
    except Exception as exc:
        log.warning("Could not load stock directory for prediction validation: %s", exc)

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

    # Validate & normalize extracted (code, name) BEFORE fetching live quotes!
    validated_items: list[dict[str, Any]] = []
    for it in parsed["predictions"][:5]:
        if not isinstance(it, dict):
            continue
        verdict = str(it.get("verdict") or "").upper()
        if verdict not in VALID_VERDICTS:
            continue
        raw_c = str(it.get("code") or "")
        raw_nm = str(it.get("name") or "").strip()[:20]
        if code_to_name:
            checked = _validate_and_fix_code_name(raw_c, raw_nm, code_to_name, name_to_code)
            if not checked:
                continue
            fixed_c, fixed_nm = checked
        else:
            fixed_c = normalize_code(raw_c)
            fixed_nm = raw_nm
            if not re.match(r"^\d{6}$", fixed_c):
                continue
        it_copy = dict(it)
        it_copy["code"] = fixed_c
        it_copy["name"] = fixed_nm
        it_copy["verdict"] = verdict
        validated_items.append(it_copy)

    if not validated_items:
        return 0

    cand_codes = list(dict.fromkeys(it["code"] for it in validated_items))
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
    for item in validated_items:
        code = item["code"]
        verdict = item["verdict"]
        name = item["name"]
        conf = min(1.0, max(0.3, float(item.get("confidence") or 0.65)))
        rationale = str(item.get("rationale") or "").strip()[:120]

        # Dedup same (pred_date, code) to avoid spamming duplicates on multi-turn follow-ups
        dup = ops.query_df(
            "SELECT pred_id FROM bot_predictions WHERE pred_date = ? AND code = ? LIMIT 1",
            (pred_date, code),
        )
        base_px = 0.0
        if code in live_px_map:
            live_px, live_nm = live_px_map[code]
            # Secondary safety guard: live quote name must agree with validated name
            if live_nm and name and _norm_stock_name(live_nm) != _norm_stock_name(name) and _norm_stock_name(name) not in _norm_stock_name(live_nm):
                log.warning("Skipped live_px for %s due to quote name mismatch (%s vs %s)", code, live_nm, name)
            else:
                base_px = live_px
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


def compute_prediction_calibration(ops: OpsDB | None = None, recent_days: int = 10) -> dict[str, Any]:
    """Compute live BULL/AVOID ratio, T+3 win-rate/dodge-rate, and auto-calibration health alert."""
    ops = ops or OpsDB()
    df = ops.query_df("SELECT * FROM bot_predictions ORDER BY pred_date DESC, pred_id DESC LIMIT 200")
    if df.empty:
        return {"total": 0, "recent_total": 0, "recent_bull": 0, "bull_win_pct": None, "avoid_dodge_pct": None, "alert": ""}

    recent_dates = sorted(df["pred_date"].astype(str).unique().tolist())[-int(recent_days) :]
    rec = df[df["pred_date"].astype(str).isin(set(recent_dates))]
    recent_total = len(rec)
    recent_bull = int((rec["verdict"] == "BULL").sum())
    recent_avoid = int((rec["verdict"] == "AVOID").sum())

    graded3 = df[df["ret_t3"].notna()]
    bull_g = graded3[graded3["verdict"] == "BULL"]
    bull_buy = bull_g[bull_g["t1_buyable"] == 1] if not bull_g.empty else bull_g
    bull_win_pct = float((bull_buy["ret_t3"] > 0).mean() * 100.0) if not bull_buy.empty else None
    bull_mean = float(bull_buy["ret_t3"].mean()) if not bull_buy.empty else None

    avoid_g = graded3[(graded3["verdict"] == "AVOID") & (graded3["close_ret_t3"].notna())]
    avoid_dodge_pct = float((avoid_g["close_ret_t3"] < 0).mean() * 100.0) if not avoid_g.empty else None

    alert = ""
    if recent_total >= 8 and recent_bull == 0:
        alert = f"⚠️【进攻端过严预警】近{len(recent_dates)}个交易日共{recent_total}条裁决中 BULL=0（全员防守），警惕风控过度收紧导致踏空真主线！"
    elif bull_win_pct is not None and len(bull_buy) >= 5 and bull_win_pct < 45.0:
        alert = f"⚠️【进攻端放水预警】BULL 可买T+3胜率仅 {bull_win_pct:.0f}%（均收益 {bull_mean:+.2f}%），须收紧进攻准入！"
    return {
        "total": len(df),
        "recent_days_cnt": len(recent_dates),
        "recent_total": recent_total,
        "recent_bull": recent_bull,
        "recent_avoid": recent_avoid,
        "bull_graded_cnt": len(bull_buy),
        "bull_win_pct": bull_win_pct,
        "bull_mean": bull_mean,
        "avoid_dodge_pct": avoid_dodge_pct,
        "alert": alert,
    }


def format_prediction_calibration_oneliner(ops: OpsDB | None = None) -> str:
    """Compact 1-line AI prediction calibration footer for evening cards."""
    cal = compute_prediction_calibration(ops=ops)
    if cal["total"] == 0:
        return ""
    b_pct = (cal["recent_bull"] / cal["recent_total"] * 100.0) if cal["recent_total"] > 0 else 0.0
    b_str = f"BULL T+3胜率 `{cal['bull_win_pct']:.0f}%`({cal['bull_mean']:+.2f}%)" if cal["bull_win_pct"] is not None else "BULL 待T+3样本"
    a_str = f"AVOID 躲跌率 `{cal['avoid_dodge_pct']:.0f}%`" if cal["avoid_dodge_pct"] is not None else "AVOID 待对账"
    line = f"📊 **AI实盘校准**（近{cal['recent_days_cnt']}日 BULL占比 `{cal['recent_bull']}/{cal['recent_total']}`={b_pct:.0f}%）：{b_str} ｜ {a_str}"
    if cal["alert"]:
        line += f"\n> {cal['alert']}"
    return line


def format_prediction_scorecard_markdown(ops: OpsDB | None = None) -> str:
    """Format live AI prediction calibration scorecard for Feishu & Web."""
    ops = ops or OpsDB()
    df = ops.query_df("SELECT * FROM bot_predictions ORDER BY pred_date DESC, pred_id DESC LIMIT 200")
    if df.empty:
        return "【AI 实盘预测战绩榜】暂无已记录的实盘个股裁决（下周开始你在飞书问个股时，系统将自动登记并在 T+1/T+3/T+5 盘后自动核对真实涨跌幅）。"

    graded3 = df[df["ret_t3"].notna()]
    cal = compute_prediction_calibration(ops=ops)
    lines = [f"**📈 AI 实盘前瞻预测自动对账榜**（累计登记 `{len(df)}` 条｜已满 T+3 对账 `{len(graded3)}` 条）："]
    if cal.get("alert"):
        lines.append(f"- {cal['alert']}")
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
