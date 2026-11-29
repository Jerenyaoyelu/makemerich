from __future__ import annotations

from pathlib import Path
import re

_KB_DIR = Path(__file__).resolve().parent / "knowledge"

_TOPIC_MAP = [
    ("01_a_share_microstructure.md", ("竞价", "微结构", "异动", "监管", "涨跌幅", "T+1", "撤单", "排雷", "公告", "ST", "创业板", "科创板", "北交所")),
    ("02_short_term_sentiment_playbook.md", ("情绪", "周期", "冰点", "高潮", "退潮", "分歧", "龙头", "中军", "补涨", "连板", "龙虎榜", "游资", "量化", "拉萨", "短线", "仓位", "小资金", "以小博大")),
    ("03_fundamentals_and_long_term.md", ("基本面", "估值", "PE", "PB", "PEG", "ROE", "财报", "业绩", "排雷", "商誉", "负债", "解禁", "长线", "底仓", "红利", "股息", "周期股", "成长股")),
    ("04_makemerich_empirical_laws.md", ("潜龙", "封单", "回测", "逆向选择", "模拟盘", "铁律", "makemerich", "筹码", "容器")),
]


def query_stock_knowledge(topic: str) -> str:
    """Retrieve relevant structured A-share investment knowledge sections by topic keyword."""
    q = (topic or "").strip()
    if not _KB_DIR.exists():
        return "知识库目录尚未初始化。"

    scored: list[tuple[int, Path]] = []
    q_low = q.lower()
    tokens = set(re.findall(r"[\u4e00-\u9fa5]{2,}|[a-z0-9+]+", q_low))

    for fname, kws in _TOPIC_MAP:
        p = _KB_DIR / fname
        if not p.exists():
            continue
        score = 0
        for kw in kws:
            if kw.lower() in q_low:
                score += 3
        text_low = p.read_text(encoding="utf-8").lower()
        for tok in tokens:
            if len(tok) >= 2 and tok in text_low:
                score += 1
        scored.append((score, p))

    scored.sort(key=lambda x: x[0], reverse=True)
    selected = [p for sc, p in scored if sc > 0][:2]
    if not selected:
        selected = [_KB_DIR / "02_short_term_sentiment_playbook.md"]

    blocks = []
    for p in selected:
        if p.exists():
            blocks.append(p.read_text(encoding="utf-8").strip())
    return "\n\n---\n\n".join(blocks)[:3800]
