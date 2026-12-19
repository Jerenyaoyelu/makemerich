# `makemerich` 量化与 AI 投研交易系统全景架构文档

> **系统定位**：面向个人小资金账户（沪深主板权限）的 **“硬量化多轨漏斗 + 统一风控排雷 + 固定五角色 AI 投委会进化 + 盘中实时守护”** 全天候半自动投研决策系统（**纯决策与风控辅助，不直接自动下单**）。  
> **核心运行形态**：双核心常驻服务——**Streamlit 6 页作战工作台（8501）** + **飞书长连接 AI 量化机器人（无需公网 IP）**，底层共享同一套本地数仓与运维数据库。

---

## 一、 系统全景分层架构

```mermaid
flowchart TD
    subgraph L1["1. 多源数据采集与外部联网层 (src/collectors & src/ic/web_search)"]
        D1["实时行情与盘口<br/>腾讯/新浪/东财 三层高可用<br/>(A股五档/09:25竞价 + 港股联动锚)"]
        D2["基本面/公告/筹码源<br/>东财实时公告/财报四件套/质押<br/>龙虎榜/PIT十大流通股东/同花顺涨停池"]
        D3["外部权威联网搜索<br/>Tavily / Bocha / Serper<br/>(近7天突发公告穿透+去噪+7x24快讯)"]
    end

    subgraph L2["2. 双引擎混合存储底座 (src/infra/storage.py)"]
        S1["分析型历史数仓<br/>DuckDB + warehouse/parquet/<br/>(daily_bars/announcements/holders_pit/lhb等)"]
        S2["事务型实时运维库<br/>SQLite WAL: warehouse/ops.db (20张表)<br/>(信号/持仓/提醒/三层记忆/预测/IC进化表)"]
    end

    subgraph L3["3. 特征引擎与统一排雷风控底座 (src/features & risk_gate)"]
        F1["大盘四态情绪熔断器<br/>S0冰点熔断 / S1切换 / S2主升 / S3趋势"]
        F2["微结构特征引擎<br/>PIT潜龙分 / 120日CYQ筹码<br/>交易所严重异动余量 / 题材聚类"]
        F3["Unified RiskGate 统一排雷闸门<br/>双重质押 / 高负债 / 30天负面公告 / 1年立案史<br/>(PASS / YELLOW / RED / UNVERIFIED Fail-Closed)"]
    end

    subgraph L4["4. 策略决策双核心 (src/strategy & src/ic)"]
        ST["五轨量化初筛与交易纪律<br/>轨一连板 / 轨二中军 / 轨三反转<br/>轨四二波 / 轨五MA20 + 长线排雷 + 09:25竞价 + 退出引擎"]
        IC["AI 投委会 v2.0 (固定五角色两轮博弈)<br/>Stage0五重体检 -> L1排雷 -> L2老陈/阿K/林博士/周总/苏总监<br/>-> 独立HTML综合研报 -> T+5/20/60自动批改与人工审批进化"]
    end

    subgraph L5["5. 全天候自动化调度与守护层 (src/jobs & live_guardian & crisis_monitor)"]
        J1["交易日定时作业链<br/>08:45盘前 / 09:25竞价 / 15:35盘后<br/>18:15晚间排雷 / 周日股东同步 / 缺日自愈"]
        J2["盘中与黑天鹅实时守护<br/>30-90s持仓/价格提醒/止损监控<br/>跌停封单骤减/开板/回封 + 港股情绪锚 + 08-23:30突发公告秒推"]
    end

    subgraph L6["6. 双端人机交互与验证层 (app/ & src/bot/ & src/backtest & src/eval)"]
        UI1["Streamlit 6页作战工作台 (8501)<br/>作战卡/竞价台/持仓/回测/记忆运维/AI投委会"]
        UI2["飞书长连接 AI 投研机器人<br/>17大实时工具 / 三层记忆 / 空头红队审核<br/>/ic /ic_list /ic_get /ic_l1 /crisis 快捷指令"]
        EV["实证回测与验证体系<br/>路径依赖回测 + PIT时间机器盲测 + 82项单元测试"]
    end

    D1 & D2 --> S1 & S2
    D3 --> IC
    S1 & S2 --> F1 & F2 & F3
    F1 & F2 & F3 --> ST & IC
    ST -->|"候选池 Top N 输入"| IC
    ST & IC --> S2
    J1 & J2 --> S1 & S2
    J1 & J2 --> UI2
    S2 & ST & IC --> UI1 & UI2
    S1 & S2 --> EV
```

---

## 二、 交易日 24 小时自动化运行时间轴

```mermaid
flowchart LR
    T0["08:00起<br/>公告/7x24舆情<br/>3-5分钟巡检"] --> T1["08:45<br/>盘前作业<br/>刷新竞价白名单"]
    T1 --> T2["09:05-09:25<br/>港股前哨+A股竞价<br/>09:18/09:25封单战报"]
    T2 --> T3["09:25:10<br/>静态竞价GO/PASS<br/>09:26持仓指引"]
    T3 --> T4["09:30-15:00<br/>30-90s盘中守护<br/>09:40/10:05雷达<br/>价格/封单/开板秒推"]
    T4 --> T5["15:35<br/>盘后全量更新<br/>五轨作战卡+自动批改"]
    T5 --> T6["16:02<br/>港股收盘情绪锚<br/>前瞻次日A股"]
    T6 --> T7["18:15<br/>晚间龙虎榜+公告<br/>负面二次排雷"]
    T7 --> T8["至23:30<br/>晚间突发立案/问询<br/>实时秒推飞书"]
```

---

## 三、 七大核心子系统详解与代码索引

### 1. 数据采集与联网情报层
- **核心模块**：[src/collectors/](file:///d:/repos/makemerich/src/collectors) + [web_search.py](file:///d:/repos/makemerich/src/ic/web_search.py)
- **关键能力**：
  - **三层高可用极速行情**（[auction_quote.py](file:///d:/repos/makemerich/src/collectors/auction_quote.py)、[em_market.py](file:///d:/repos/makemerich/src/collectors/em_market.py)）：腾讯 → 新浪 → 东财自动容灾切换，`<2s` 拉取 80 只竞价盘口，强制 `trust_env=False` 免疫本地代理异常。
  - **历史 K 线与复权自愈**（[em_kline.py](file:///d:/repos/makemerich/src/collectors/em_kline.py)、[em_corporate_actions.py](file:///d:/repos/makemerich/src/collectors/em_corporate_actions.py)）：支持搜狐/腾讯/东财多源批拉、熔断退避及除权清洗。
  - **基本面/资金流/公告/股东/涨停池**：[em_fundamentals.py](file:///d:/repos/makemerich/src/collectors/em_fundamentals.py)（含新浪主力资金兜底与腾讯估值兜底）、[em_announcements.py](file:///d:/repos/makemerich/src/collectors/em_announcements.py)、[em_holders.py](file:///d:/repos/makemerich/src/collectors/em_holders.py)、[em_lhb.py](file:///d:/repos/makemerich/src/collectors/em_lhb.py)、[ths_pool.py](file:///d:/repos/makemerich/src/collectors/ths_pool.py)。
  - **外部权威联网搜索**（[web_search.py](file:///d:/repos/makemerich/src/ic/web_search.py)）：支持 **Tavily / Bocha / Serper** 可插拔，具备 **近 7 天突发新闻 + 最新公告标题自动穿透检索**、权威财经源白名单、股吧/财富号/售楼处/二手 AI 站黑名单过滤，以及 `≤30天 / 31–90天 / >90天` 时效硬分级。

---

### 2. 双引擎存储底座（`warehouse/`）
- **核心模块**：[storage.py](file:///d:/repos/makemerich/src/infra/storage.py)
- **分析型 Parquet 数仓（`DuckDBWarehouse`）**：所有写盘均走原子临时文件 + `os.replace` 防并发损坏。
  - `daily_bars`（2018–2026 主板日线）、`index_bars`（上证/深证A指等法定异动基准指数）、`announcements`（历年公告）、`holders_pit`（严格按公告生效日截断的十大流通股东）、`limit_up_pool`（涨停池）、`lhb_seats`（龙虎榜）、`corporate_actions`（分红送转）、`latest_snapshot.parquet`。
- **事务型运维库（`OpsDB` / `warehouse/ops.db`，SQLite WAL）**：共 **20 张表**，覆盖：
  - 交易流水与信号：`daily_signals`, `reversal_signals`, `regime_history`, `watchlist_0925`, `auction_decisions`, `positions`, `price_alerts`, `job_runs`, `backtest_reports`, `app_settings`；
  - AI 助理记忆与记分板：`bot_chat_history`, `bot_session_summary`, `bot_memory_items`, `bot_watchlist`, `bot_predictions`；
  - AI 投委会与进化档案：`ic_sessions`, `ic_agent_opinions`, `ic_agent_lessons`, `ic_agent_weights`。

---

### 3. 量化特征与 Unified RiskGate 统一风控层
- **特征引擎**（[src/features/](file:///d:/repos/makemerich/src/features)）：
  - [market_regime.py](file:///d:/repos/makemerich/src/features/market_regime.py)：因果无未来函数的 **4 态大盘情绪周期路由**（`S0_MELTDOWN` / `S1_ICE_SWITCH` / `S2_RELAY_BULL` / `S3_TREND_CAPACITY`），驱动全局仓位上限与冷却熔断；
  - [capital_score.py](file:///d:/repos/makemerich/src/features/capital_score.py)：PIT 潜龙资金评分；
  - [chip_distribution.py](file:///d:/repos/makemerich/src/features/chip_distribution.py)：120 日换手衰减 CYQ 筹码获利盘/套牢峰测算；
  - [reg_pressure.py](file:///d:/repos/makemerich/src/features/reg_pressure.py)：交易所 10 日 +100% / 30 日 +200% 严重异动精确余量；
  - [theme_cluster.py](file:///d:/repos/makemerich/src/features/theme_cluster.py)：同义词归一与主线题材聚类。
- **统一排雷闸门**（[risk_gate.py](file:///d:/repos/makemerich/src/strategy/risk_gate.py)）：
  - 全系统所有选股器、X 光诊断、空头红队与 AI 投委会共享的 **Fail-Closed 排雷标准**——输出 `PASS / YELLOW / RED / UNVERIFIED`，覆盖总股本及推算控股股东双重质押、极端高负债率、近 30 日负面公告与近 1 年立案/监管处罚史。

---

### 4. 五轨量化策略矩阵与交易纪律层
- **核心模块**：[src/strategy/](file:///d:/repos/makemerich/src/strategy) + [settings.yaml](file:///d:/repos/makemerich/config/settings.yaml)

| 策略轨道 | 核心文件 | 定位与适用场景 | 核心风控护栏 |
| :--- | :--- | :--- | :--- |
| **轨一 · 小盘连板潜龙** | [funnel.py](file:///d:/repos/makemerich/src/strategy/funnel.py) | 短线连板主升龙头（S2 周期） | 单票上限 `12%`，严重异动红牌与负面公告一票否决 |
| **轨二 · 主线容量中军** | [funnel.py](file:///d:/repos/makemerich/src/strategy/funnel.py) | 主线核心大容量趋势中军（S2/S3） | 单票上限 `22%`，`09:25` 静态竞价区间校验 |
| **轨三 · 冰点恐慌反转** | [reversal_scanner.py](file:///d:/repos/makemerich/src/strategy/reversal_scanner.py) | S0/S1 冰点错杀超跌波段（8年回测验证） | 单票上限 `25%`，`RiskGate` 强制排雷 |
| **轨四 · 妖股二波观察池** | [second_wave.py](file:///d:/repos/makemerich/src/strategy/second_wave.py) | 前期连板妖股回调健康缩量回踩 MA5 二波 | 严禁 T+1~T+2 接飞刀，强制缩量达标 |
| **轨五 · 低波强趋势 MA20** | [rps_trend.py](file:///d:/repos/makemerich/src/strategy/rps_trend.py) | 7 年 PIT 验证低波强趋势回踩 MA20 波段 | 高胜率稳健波段，过滤极端高波妖股 |
| **长线基本面排雷 + 全市场选股** | [fundamental_screener.py](file:///d:/repos/makemerich/src/strategy/fundamental_screener.py) / [market_screener.py](file:///d:/repos/makemerich/src/strategy/market_screener.py) | 主板长线底仓四件套排雷 & 3,100+ 主板多条件实时/盘后动态筛选 | 自动剔除强周期低 PE 陷阱、高商誉与质押雷 |
| **竞价与退出纪律引擎** | [auction_rules.py](file:///d:/repos/makemerich/src/strategy/auction_rules.py) / [exit_engine.py](file:///d:/repos/makemerich/src/strategy/exit_engine.py) | `09:25` 静态 GO/PASS 裁决 & 持仓交易日/止盈/止损/跌停排队指令 | 10:30 买点关闸、T+1 锁仓感知、硬止损红线 |

---

### 5. AI 投委会 v2.0（固定五角色博弈 + 自我进化引擎）
- **核心模块**：[config/ic_agents.yaml](file:///d:/repos/makemerich/config/ic_agents.yaml) + [src/ic/](file:///d:/repos/makemerich/src/ic)
- **固定五位资深交易员**（不可变人格内核 + 各自独立进化的 `verified` 经验库）：
  1. **老陈（`value_pm`）**：机构价值与安全边际（现金流/ROE/PB/治理折价）；
  2. **阿K（`event_trader`）**：游资与事件驱动（量价筹码/换手/情绪拐点）；
  3. **林博士（`industry_growth_trader`）**：产业趋势与成长（真盈利引擎 vs PPT 题材）；
  4. **周总（`risk_short_hawk`）**：信用排雷风控官（**永久一票否决权 `VETO`**，免受短期进攻胜率降权）；
  5. **苏总监（`quant_macro_trader`）**：量化主席（结合情绪态与动态权重输出最终裁决 JSON 与五大风向标）。
- **六大工程护栏**：
  1. **Stage 0 五重数据体检闸门**（[data_verifier.py](file:///d:/repos/makemerich/src/ic/data_verifier.py)）：行情时效/复权对账、近 25 条实时公告合并、RiskGate、代码名称与量纲校验、联网源校验，输出 `PASS / DEGRADED / FAIL`（`FAIL` 直接 `Fail-Closed` 锁死 `DATA_BLOCKED`）；
  2. **L1/L2 两级漏斗**（[debate_engine.py](file:///d:/repos/makemerich/src/ic/debate_engine.py)）：经济模型跑 L1 周总速审（~8 秒刷掉带雷股），强推理模型（`>=4096` Token 推理预算）仅对精选 Top 1–2 只跑 L2 五人两轮并发博弈；
  3. **自动输出独立 HTML 联合综合调研报告**（[report_html.py](file:///d:/repos/makemerich/src/ic/report_html.py)）：每次 L2 调研必归档至 `reports/ic/` 与 `ops.db`，含综述、对比表、风向标、双栏博弈实录与事实基线溯源；
  4. **自动批改与冷启动权重锁**（[grader.py](file:///d:/repos/makemerich/src/ic/grader.py)）：每日 `15:35` 自动回填 T+5/T+20/T+60 真实收益与 Brier 校准度，单桶样本 `N < 15` 严格锁定基准权重防过拟合；
  5. **人工审批经验蒸馏**（[distiller.py](file:///d:/repos/makemerich/src/ic/distiller.py)）：按角色边界蒸馏 `EDGE/PITFALL` 草稿（`candidate`），经用户在 Streamlit 审批后才晋升 `verified` 生效，后续实证命中率 `<40%` 自动下线；
  6. **脱敏 PIT 时间机器盲测**（[pit_backtest.py](file:///d:/repos/makemerich/src/ic/pit_backtest.py)）：代码/名称/实控人强制匿名化防大模型背答案，林博士自动标 `PIT_EXCLUDED` 避免无新闻冤杀。

---

### 6. 全天候任务调度、盘中守护与危机盯盘
- **离线批处理任务**（[src/jobs/](file:///d:/repos/makemerich/src/jobs)）：`job_pre_market`（08:45）、`job_auction_0925`（09:25）、`job_post_close`（15:35）、`job_evening_enrich`（18:15）、`job_weekly_sync`（周日 20:00）、`catchup_sync`（缺日自动检测补齐）。
- **盘中守护线程**（[live_guardian.py](file:///d:/repos/makemerich/src/bot/live_guardian.py)）：随飞书机器人常驻，负责内置工作日定时触发、持仓简报（09:26/11:31/14:45）、盘中早盘雷达（09:40/10:05）、用户自定义价格预警与真实资金池核算。
- **黑天鹅/跌停专项监控**（[crisis_monitor.py](file:///d:/repos/makemerich/src/bot/crisis_monitor.py)）：支持五档封单骤减（≥35%）、撬板开板、回封跌停秒推；支持 **港股同系情绪锚联动**（如 `03800.HK` 翻红/深跌/16:02 收盘前瞻）与 `08:00–23:30` 实时公告/7×24 快讯秒推。

---

### 7. 双端人机交互与实证验证体系
- **飞书长连接 AI 量化机器人**（[feishu_ai_bot.py](file:///d:/repos/makemerich/src/bot/feishu_ai_bot.py) + [quant_tools.py](file:///d:/repos/makemerich/src/bot/quant_tools.py)）：
  - **17 个原生 Function-Calling 工具**（覆盖行情、五轨选股、个股 X 光+CYQ、多股对比、基本面、资金流/龙虎榜、板块轮动、新闻、持仓/自选/提醒管理、知识库、黑天鹅盯盘、AI 投委会）；
  - **三层 AI 记忆系统**（[memory_manager.py](file:///d:/repos/makemerich/src/bot/memory_manager.py)）：L1 会话摘要 + L2 永久交易画像 + L3 艾宾浩斯衰减复盘教训与个股笔记；
  - **红队空头审核（Bear Critic）** + **预测自动记分板**（[prediction_tracker.py](file:///d:/repos/makemerich/src/bot/prediction_tracker.py)）+ 多模态看图识别 + 快捷指令（`/ic`, `/ic_l1`, `/ic_list`, `/ic_get`, `/crisis`, `/run_auction`, `/run_post_close`, `/catchup`）。
- **Streamlit 6 页作战台**（[app/main.py](file:///d:/repos/makemerich/app/main.py)）：
  1. [1_今日作战卡.py](file:///d:/repos/makemerich/app/pages/1_今日作战卡.py) — 四态情绪横幅与五轨今日候选作战卡
  2. [2_竞价确认台_0925.py](file:///d:/repos/makemerich/app/pages/2_竞价确认台_0925.py) — 09:25 静态竞价 GO/PASS 确认
  3. [3_持仓与退出纪律.py](file:///d:/repos/makemerich/app/pages/3_持仓与退出纪律.py) — 实盘/模拟持仓监控、纪律备注与 60 笔训练面板
  4. [4_七年回测与复盘.py](file:///d:/repos/makemerich/app/pages/4_七年回测与复盘.py) — 2019–2026 路径依赖回测审计与统计准入
  5. [5_AI记忆与自选运维.py](file:///d:/repos/makemerich/app/pages/5_AI记忆与自选运维.py) — 双轨自选、三层记忆清洗、预测战绩与数仓补齐
  6. [6_AI投委会深度研判.py](file:///d:/repos/makemerich/app/pages/6_AI投委会深度研判.py) — L1/L2 投委会发起、HTML 综合研报预览下载、五专家战绩榜、经验人工审批台与脱敏 PIT 盲测
- **回测与质量防线**：路径依赖回测器（[simulator.py](file:///d:/repos/makemerich/src/backtest/simulator.py) + [stats.py](file:///d:/repos/makemerich/src/backtest/stats.py)）、分层 PIT 时间机器评估（[pit_time_machine.py](file:///d:/repos/makemerich/src/eval/pit_time_machine.py)）、以及 **82 项自动化单元测试与历史回归测试**（[tests/](file:///d:/repos/makemerich/tests)）。

---

## 四、 当前系统边界与后续演进方向

> [!TIP]
> **当前边界（清晰克制，保障安全）**：
> - **半自动执行**：系统只产出结构化信号、风控警报与纪律指令，**不接入券商实盘自动下单**（规避程序化异常发单与合规风险）；
> - **免费行情延迟边界**：A 股五档/分时近乎实时，但免费港股源（`03800.HK` / `00763.HK`）盘中约有 15 分钟延迟，关键竞价撤单仍需人眼核对券商 App；
> - **单机本地优先**：支持 Windows 本机一键常驻运行，同时也已内置 `Dockerfile` / `docker-compose.yml` / `deploy/Caddyfile` 可随时迁移至火山引擎等云服务器。
