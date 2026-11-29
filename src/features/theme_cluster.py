from __future__ import annotations

import re
from typing import Any

import pandas as pd

from src.infra.config import load_concept_stopwords, load_concept_synonyms

SPLIT_RE = re.compile(r"[+、;；：:,，/\s]+")
STOPWORD_REGEX = re.compile(r"(?:国资$|字辈$|三季报|中报增长|年报增长|业绩预|回购|增持|复牌|摘帽|扭亏)")


def parse_high_days_to_boards(hd: str) -> tuple[int, int]:
    """Return (boards, is_pure_streak) from strings like '首板', '3天3板', '4天3板'."""
    s = str(hd or "首板").strip()
    if s in ("", "首板", "1"):
        return 1, 1
    m = re.match(r"^(\d+)天(\d+)板$", s)
    if m:
        d, b = int(m.group(1)), int(m.group(2))
        return b, int(d == b)
    m2 = re.match(r"^(\d+)连板$", s)
    if m2:
        b = int(m2.group(1))
        return b, 1
    return 1, 0


def extract_atomic_concepts(raw_reason: str) -> tuple[list[str], list[str]]:
    """Split THS raw_reason into (canonical_themes, aux_tags)."""
    synonyms = load_concept_synonyms()
    stopwords = load_concept_stopwords()
    tokens = [t.strip() for t in SPLIT_RE.split(str(raw_reason or "")) if t.strip()]
    themes: list[str] = []
    aux: list[str] = []
    for tok in tokens:
        if tok in stopwords or STOPWORD_REGEX.search(tok):
            aux.append(tok)
            continue
        canon = synonyms.get(tok, tok)
        if canon in stopwords or STOPWORD_REGEX.search(canon):
            aux.append(canon)
        elif canon not in themes:
            themes.append(canon)
    return themes, aux


def cluster_daily_themes(
    pool_df: pd.DataFrame,
    float_map: dict[str, float] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Cluster a single day's limit-up pool into cross-industry themes & 4-tier roles:
    - SPACE_LEADER: highest board in effective mainline (and top-2 first_time/order_amount)
    - CAPACITY_CORE: top-2 amount/float >= 35亿 in mainline, sealed before 13:30
    - ELASTIC_20CM: gem/star leader in mainline
    - TAIL_FOLLOWER: >= 2 boards behind leader & first_time >= 14:00 (HARD VETO!)
    Returns (enriched_pool_df, mainline_summary_df).
    """
    if pool_df.empty:
        return pool_df.copy(), pd.DataFrame()

    df = pool_df.copy()
    parsed = df["high_days"].map(parse_high_days_to_boards)
    df["boards"] = [p[0] for p in parsed]
    df["is_pure_streak"] = [p[1] for p in parsed]
    df["first_time_clean"] = df["first_time"].fillna("15:00:00").replace("", "15:00:00")
    if float_map:
        df["pit_free_yi"] = df["code"].map(float_map).fillna(30.0)
    elif "pit_free_yi" not in df.columns:
        df["pit_free_yi"] = 30.0

    # Expand atomic concepts
    exp_rows = []
    stock_themes: dict[str, list[str]] = {}
    for _, r in df.iterrows():
        themes, _ = extract_atomic_concepts(r.get("raw_reason", ""))
        stock_themes[r["code"]] = themes
        for th in themes:
            exp_rows.append(
                {
                    "theme": th,
                    "code": r["code"],
                    "boards": r["boards"],
                    "order_amount": float(r.get("order_amount") or 0.0),
                }
            )

    if not exp_rows:
        df["main_theme"] = "独立/无主线"
        df["theme_cnt"] = 1
        df["theme_tier"] = "单点"
        df["role"] = "SOLO"
        return df, pd.DataFrame()

    exp = pd.DataFrame(exp_rows)
    total_zt = len(df)
    min_theme_cnt = 3 if total_zt < 35 else 5

    summary = (
        exp.groupby("theme")
        .agg(
            theme_cnt=("code", "nunique"),
            max_boards=("boards", "max"),
            tier_levels=("boards", "nunique"),
            total_seal_yi=("order_amount", lambda s: round(s.sum() / 1e8, 2)),
        )
        .reset_index()
        .sort_values(["theme_cnt", "max_boards", "total_seal_yi"], ascending=False)
    )
    summary["is_mainline"] = (
        (summary["theme_cnt"] >= min_theme_cnt)
        & (summary["max_boards"] >= 2)
        & (summary["tier_levels"] >= 2)
    ).astype(int)

    # Build tier ladder string like "5-3-2-1"
    ladder_map = (
        exp.groupby("theme")["boards"]
        .apply(lambda s: "-".join(str(x) for x in sorted(s.unique(), reverse=True)[:4]))
        .to_dict()
    )
    summary["ladder"] = summary["theme"].map(ladder_map)
    theme_cnt_map = summary.set_index("theme")["theme_cnt"].to_dict()
    mainline_set = set(summary[summary["is_mainline"] == 1]["theme"])
    max_board_map = summary.set_index("theme")["max_boards"].to_dict()

    # Assign unique main_theme per stock (prefer highest N_k mainline, else highest N_k theme)
    main_themes = []
    main_cnts = []
    main_tiers = []
    for _, r in df.iterrows():
        ths = stock_themes.get(r["code"], [])
        if not ths:
            main_themes.append("独立/无主线")
            main_cnts.append(1)
            main_tiers.append("单点")
            continue
        ml_ths = [t for t in ths if t in mainline_set]
        chosen_pool = ml_ths if ml_ths else ths
        best = max(chosen_pool, key=lambda t: (theme_cnt_map.get(t, 0), max_board_map.get(t, 0)))
        main_themes.append(best)
        main_cnts.append(int(theme_cnt_map.get(best, 1)))
        main_tiers.append(f"{best}[{theme_cnt_map.get(best, 1)}家|{ladder_map.get(best, '1')}]")

    df["main_theme"] = main_themes
    df["theme_cnt"] = main_cnts
    df["theme_tier"] = main_tiers

    # Assign 4-tier roles within each main_theme
    roles = ["MID_ACTIVE"] * len(df)
    df = df.reset_index(drop=True)
    for th, grp in df.groupby("main_theme"):
        # Explicitly label isolated single/pair stocks outside mainline as SOLO (never fake MID_ACTIVE!)
        if th == "独立/无主线" or (th not in mainline_set and theme_cnt_map.get(th, 1) <= 2):
            for idx in grp.index:
                roles[idx] = "SOLO"
            continue
        top_b = grp["boards"].max()
        global_top_b = max_board_map.get(th, top_b)
        # Rank within theme by (boards DESC, first_time ASC, order_amount DESC)
        ranked = grp.sort_values(
            ["boards", "first_time_clean", "order_amount"], ascending=[False, True, False]
        )
        # SPACE_LEADER must be >= 2 boards and near the theme's true height (eliminates fake 1-board leaders!)
        leader_idxs = (
            set(ranked[ranked["boards"] == top_b].head(2).index)
            if (top_b >= 2 and top_b >= global_top_b - 1)
            else set()
        )
        cap_ranked = grp[
            (grp["pit_free_yi"] >= 35.0) & (grp["first_time_clean"] <= "13:30:00")
        ].sort_values("pit_free_yi", ascending=False)
        cap_idxs = set(cap_ranked.head(2).index)
        gem_ranked = grp[grp["board"].isin(["gem", "star"])].sort_values(
            ["boards", "first_time_clean"], ascending=[False, True]
        )
        gem_idxs = set(gem_ranked.head(1).index)

        for idx in grp.index:
            row = df.loc[idx]
            if idx in leader_idxs and th in mainline_set:
                roles[idx] = "SPACE_LEADER"
            elif idx in cap_idxs and th in mainline_set:
                roles[idx] = "CAPACITY_CORE"
            elif idx in gem_idxs and th in mainline_set:
                roles[idx] = "ELASTIC_20CM"
            elif (top_b - row["boards"] >= 2) and row["first_time_clean"] >= "14:00:00":
                roles[idx] = "TAIL_FOLLOWER"
            else:
                roles[idx] = "MID_ACTIVE"

    df["role"] = roles
    return df, summary
