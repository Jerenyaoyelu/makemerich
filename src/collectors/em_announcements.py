from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
import re
from typing import Any

import pandas as pd

from src.infra.calendar import map_publish_ts_to_trade_date, normalize_code
from src.infra.http_client import build_session, request_with_retry
from src.infra.logger import get_logger

log = get_logger("collectors.em_announcements")

EM_ANN_URL = "https://np-anotice-stock.eastmoney.com/api/security/ann"

# Positive hard-catalyst patterns (3-layer filter)
POS_L1_CONTROL = re.compile(
    r"(?:控制权|控股权|实际控制人|实控人).{0,4}(?:拟|将|可能)?(?:发生)?变更|要约收购报告书|收购报告书"
)
POS_L1_RESTRUCTURE = re.compile(r"重大资产重组|发行股份购买资产|借壳|重组预案|资产置换")
POS_L2_TRANSFER = re.compile(r"协议转让|股权转让|股份转让|权益变动报告书")

# Noise exclusions for positive catalysts (strictly blocks routine quarterly supervision/revisions!)
POS_NOISE_EXCLUDE = re.compile(
    r"进展|终止|取消|不构成|完成过户|过户完成|实施完毕|核查|问询函|回复|法律意见书|核查意见|"
    r"持续督导|督导意见|主办人|保荐代表人|修订稿|修订说明|财务顾问|简式权益变动|低于5%|"
    r"股东会|董事会.*说明|前十大股东|批复|注册稿"
)

# Hard negative veto (red-card block for next-day buying!)
NEG_VETO_PATTERN = re.compile(
    r"减持|减持计划|澄清公告|不涉及|问询函|关注函|监管工作函|监管函|监管警示|通报批评|纪律处分|"
    r"立案调查|立案告知书|业绩预亏|预亏|退市风险|终止上市|面值退市|低于1元|强赎|"
    r"严重异常波动|停牌核查|重点监控|违规担保|资金占用|风险提示.*终止|"
    r"募投.{0,10}(?:延期|终止|变更|调减|取消)|调减募集资金|"
    r"(?:调减|变更|终止).{0,16}永久补充流动资金|重大合同终止|放弃.{0,12}优先认购权"
)

# Severe regulatory/delisting red cards looked back 60 calendar days
SERIOUS_NEG_PATTERN = re.compile(
    r"立案调查|立案告知书|退市风险|终止上市|面值退市|违规担保|资金占用"
)


def classify_announcement_title(title: str) -> tuple[str, int, int]:
    """Return (catalyst_type, is_excluded_noise, is_neg_veto)."""
    t = str(title or "").strip()
    is_neg = int(bool(NEG_VETO_PATTERN.search(t)))
    is_noise = int(bool(POS_NOISE_EXCLUDE.search(t)))
    cat = "NONE"
    if not is_noise:
        if POS_L1_CONTROL.search(t):
            cat = "L1_CONTROL_CHANGE"
        elif POS_L1_RESTRUCTURE.search(t):
            cat = "L1_RESTRUCTURE"
        elif POS_L2_TRANSFER.search(t):
            cat = "L2_EQUITY_TRANSFER"
    return cat, is_noise, is_neg


def fetch_stock_announcements(
    code: str,
    page_size: int = 30,
    trading_dates: list[str] | None = None,
    session=None,
) -> pd.DataFrame:
    """Fetch recent announcements for a single stock with strict PIT effective_trade_date."""
    c = normalize_code(code)
    s = session or build_session()
    params = {
        "sr": -1,
        "page_size": page_size,
        "page_index": 1,
        "ann_type": "A",
        "client_source": "web",
        "stock_list": c,
        "f_node": 0,
        "s_node": 0,
    }
    resp = request_with_retry(s, EM_ANN_URL, params=params, timeout=10)
    items = (resp.json().get("data") or {}).get("list") or []
    rows = []
    for it in items:
        art_code = str(it.get("art_code") or "")
        title = str(it.get("title") or "").strip()
        disp_ts = str(it.get("display_time") or "").strip()[:19]
        notice_ts = str(it.get("notice_date") or "").strip()[:19]
        pub_ts = disp_ts if (disp_ts and not disp_ts.endswith("00:00:00")) else (notice_ts or disp_ts)
        cat, is_noise, is_neg = classify_announcement_title(title)
        eff_td = map_publish_ts_to_trade_date(pub_ts, trading_dates) if trading_dates else pub_ts[:10]
        rows.append(
            {
                "ann_id": art_code or f"{c}_{pub_ts}_{hash(title)}",
                "code": c,
                "publish_ts": pub_ts,
                "effective_trade_date": eff_td or pub_ts[:10],
                "title": title,
                "catalyst_type": cat,
                "is_excluded": is_noise,
                "is_neg_veto": is_neg,
            }
        )
    return pd.DataFrame(rows)


def fetch_announcements_for_codes(
    codes: list[str],
    trading_dates: list[str] | None = None,
    workers: int = 8,
    page_size: int = 25,
) -> pd.DataFrame:
    """Concurrently fetch recent announcements for candidate pool (e.g., 30-80 limit-up stocks)."""
    unique_codes = list(dict.fromkeys(normalize_code(c) for c in codes))
    frames = []

    def _task(c: str) -> pd.DataFrame:
        s = build_session()
        return fetch_stock_announcements(c, page_size=page_size, trading_dates=trading_dates, session=s)

    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(_task, c) for c in unique_codes]
        for f in as_completed(futs):
            try:
                df = f.result()
                if not df.empty:
                    frames.append(df)
            except Exception as exc:
                log.warning("Announcement fetch failed: %s", exc)
    if not frames:
        return pd.DataFrame()
    return pd.concat(frames, ignore_index=True).drop_duplicates(subset=["ann_id"]).reset_index(drop=True)
