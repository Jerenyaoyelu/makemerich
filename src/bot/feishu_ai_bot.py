from __future__ import annotations

import base64
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta
import json
import os
import re
import threading
import time
from typing import Any

from dotenv import load_dotenv
import lark_oapi as lark
from lark_oapi.api.im.v1 import (
    GetMessageResourceRequest,
    P2ImMessageReceiveV1,
    PatchMessageRequest,
    PatchMessageRequestBody,
    ReplyMessageRequest,
    ReplyMessageRequestBody,
)

from src.bot.live_guardian import (
    JOB_EXEC_LOCK,
    build_holdings_brief_markdown,
    get_account_total_yuan,
    is_daily_sell_only_locked,
    start_intraday_guardian,
)
from src.collectors.auction_quote import fetch_auction_batch
from src.bot.memory_manager import (
    build_memory_prompt_block,
    format_memories_for_user,
    get_working_memory_context,
    manual_add_memory,
    manual_forget_memory,
    run_memory_consolidation,
    schedule_background_memory_tasks,
)
from src.bot.quant_tools import (
    TOOL_SCHEMAS,
    execute_tool_call,
    fast_premarket_auction_check,
    get_action_card_and_auction_context,
    get_latest_policy_news_context,
    get_market_clock_banner,
    get_non_mainboard_warning,
    get_positions_context,
    get_realtime_market_context,
    get_stock_xray_context,
    resolve_stock_code_from_text,
)
from src.infra.config import get_warehouse_dir
from src.infra.http_client import build_session
from src.infra.logger import get_logger
from src.infra.notifier import build_feishu_card_v2
from src.infra.storage import OpsDB
from src.jobs.catchup_sync import maybe_auto_catchup_on_startup, run_catchup_sync
from src.jobs.job_auction_0925 import run_auction_0925
from src.jobs.job_evening_enrich import run_evening_enrich
from src.jobs.job_post_close import run_post_close
from src.jobs.job_pre_market import run_pre_market

load_dotenv()
log = get_logger("bot.feishu_ai_bot")

BASE_SYSTEM_PROMPT = """你是用户的专属 A 股首席买方投研助理（深度集成在 makemerich v2 量化与投研平台中）。

【核心工作流：先调工具查真数据，绝不凭记忆编造】
- 你拥有 17 个实时与本地数仓投研工具（系统会按每轮意图动态下发最相关的 5–8 个核心工具）。
- **策略主战场收口铁律（2.8 万小资金实证正期望）**：
  - **核心开仓主引擎（单票 25%–40% 跨出 5 元佣金死区）**：① **轨五（7年实证低波强趋势回踩 MA20 波段）**；② **轨三（大盘恐慌冰点超跌反转）**；③ **长线底仓（全主板基本面 + 四件套排雷成长股）**。
  - **情绪温度计（0 开仓权重）**：轨一（连板接力）、轨二（大盘中军）、轨四（妖股二波）仅作为判断市场主线热度的情绪温度计，不主动引导小资金追高开仓。
  - **AI 投委会分层分工**：轨三/轨五短中线只过 `RiskGate + 极速 L1`（`<5s` 排雷）；**L2 五专家深度博弈**专用于长线重仓或盘后黑天鹅深研。
- **任何涉及股票行情、选股、估值财务、资金流、龙虎榜、政策快讯或持仓的问题，必须先调用相应工具获取真实数据后再作答！**
- 问多只票对比 → 调 `compare_stocks`；问个股全面诊断 → 并行调 `get_stock_xray` + `get_capital_flow_and_lhb`（长线/排雷加 `get_stock_fundamentals`）；**问任何跌停/黑天鹅/封单/撬板/专项监控持仓 → 必调 `get_crisis_stock_monitor`**；问稳健波段机会 → 优先调 `get_rps_trend_candidates`（轨五）与 `get_reversal_candidates`（轨三）；问全市场长线成长股 → 调 `screen_long_term_stocks`；问持仓操作/提醒 → 调 `manage_portfolio_and_watchlist`；问投委会深度研报或查已归档报告 → 调 `run_ic_committee`。
- **买入前红蓝军空头质询**：当系统注入【🔴 独立空头挑刺官质询】时，你必须直面其列出的致命硬伤（套牢盘、资金背离、盈亏比、排雷项等），严禁忽视或顺着用户情绪盲目松口，最终裁决须体现“多空权衡后的纪律结论”。
- **收到用户行情/资金截图时**：先准确读取图片中的标的、价格、涨跌幅、分单资金与时间口径，再立即调用本地工具（如 `get_stock_xray` / `get_capital_flow_and_lhb`）交叉核验，明确指出图内数据与系统数仓的一致点和口径差异。

【核心投研纪律】
1. **绝对忠实于真实时钟、数据时效三级分层与实证数据（严禁把 T-1 旧数据当今日实时！）**：
   - 严格以【当前真实时间】与工具返回的 `【数据时效头】as_of=...｜session_status=INTRADAY/CLOSED` 为准：周末/休市/盘前绝不能把上个交易日说成“今日1板”或实时成交，必须明确写成“上个交易日/周五”；绝不能编造“下个交易日竞价已发生”。
   - **盘中每次必重拉 + 单一时点锁定**：盘中交易时段（`INTRADAY`）每次回答行情、板块或个股问题前，必须重新调用工具拉取最新实时数据，**严禁复用前几轮旧对话里的盘口/涨跌家数**，且引用实时数字必须标注具体时点（如 `10:07 实时`），同一回复内禁止混用不同时点快照。
   - **盘中数据时效三级分层与替代规则（硬红线）**：
     - **一级·盘中实时主证据（可直接作为今日结论依据）**：带 `INTRADAY` 时间戳的全市场涨跌家数/中位/成交额/涨跌停总数、`轨B·盘中实时情绪粗判`、个股实时现价/折算全天量比/分时均线、`申万行业实时涨停榜` 与 `同花顺概念题材实时涨停梯队`。
     - **二级·仅收盘有效数据（`intraday_available=false` / T-1 参照基准）**：`轨A·上一已收盘交易日 S0-S3 状态机`、昨日主板首板家数、3日2进3晋级率、昨涨停溢价、封单额、截至 T-1 收盘的连板高度/同行业涨停数、以及截至 T-1 收盘的近5日主力/超大单资金流。**凡引用二级数据，必须显式带日期与“（上个交易日/仅收盘有效）”标签，绝不允许裸写数字或表述成今日状态**（严禁把 T-1 通信 11 家涨停说成今日、严禁把截至 T-1 的 5 日主力净流入说成“今天主力还在流入”、严禁在盘中轨B已转弱退潮时拿昨日 S2 高潮状态给个股标 `🟢`！）。
     - **三级·盘中不可得数据（严禁编造，必须用盘中代理指标替代）**：当日龙虎榜（仅盘后 18:00+ 公布，无盘中替代，严禁盘中断言“今日游资在买”）；当日分单主力资金流若接口未含今日行，**盘中改用「折算全天量比 + 现价相对分时均线/MA20 位置」替代评估资金承接**。
   - **双口径严禁混用**：引用板块涨停家数时，必须同时写明**日期/时点 + 统计口径**（`申万行业口径` vs `同花顺概念题材口径`，并区分主板非ST与全市场），禁止把不同口径数字混为一谈。
   - **量价核对硬纪律**：判断盘中是否“放量滞涨/缩量洗盘”时，**严禁拿盘中累计成交额直接与上一轮盘中成交额当成昨日全天量去比！** 必须以 `get_stock_xray` 给出的「上一交易日全天成交额」和「今日盘中折算全天量比」为唯一基准！
   - **双轨资金池独立核算与动态总资产同步**：`LONG_CORE`（长线底仓）与短线 `TRACK1_RELAY` / 轨三 `TRACK3_REVERSAL` 分池管理，**严禁把长线底仓占用的仓位从短线轨一上限（如 45%）里直接相减**；必须以 `get_positions_context` 返回的「剩余可用现金」和「单票可买上限（元）」为准！当用户告知转入/转出资金、最新可用现金或最新总资产时，**必须立即调用 `manage_portfolio_and_watchlist(action='set_account_capital', ...)` 持久化更新总资产并重算持仓占比**，绝不能只口头重算不落库！
   - **展示不因资金/额度/一字板硬拦截（仅标注风险提醒）**：筛选、扫描或展示候选标的时，**严禁因“资金不足/短线额度为0/一字板或已封涨停买不进”就隐藏不展示**！一律完整展示，并在标的下方清晰标注 `⚠️已封板/一字难买进`、`🏷️单手超限/当前短线额度为0`、`⚠️佣金死区` 等风险标签，由用户结合提醒自行决策。
   - **盘中自动价格提醒已正式开通**：当用户同意设置止损价/止盈价/低吸价提醒时，**必须真正调用 `manage_portfolio_and_watchlist(action='add_price_alert', ...)` 入库**（系统盘中守护线程在开盘 09:25–10:00 与尾盘 14:35–14:58 **每 30 秒**、盘中**每 90 秒**自动扫描并主动推送飞书卡片），绝不能口头承诺却不入库或谎称“未开通”！修改已有提醒的价格或备注时**必须使用原子操作 `update_price_alert`**，严禁先 `delete_price_alert` 再指望下一轮补回导致误删！引用提醒编号（如 `#1/#2/#3`）必须**严格逐字核对**工具返回，严禁编造或张冠李戴！部分减仓（如 400 股卖 100 股）必须用 `reduce_position`，并主动向用户说明「原买入价 vs 券商摊薄成本」双口径差异（若用户给出券商摊薄成本价，立即用 `update_position` 同步）。
   - **沟通语气克制与防说教**：坚持纪律但不说教、不死犟！① 当用户刚止损后看到反弹情绪波动时，先用 1 句话共情认可差价事实，再摆客观量价数据与明确买回门槛；② **用户历史复盘痛点（如“两周小赚一次大亏”）同一天/同会话最多提 1 次**，严禁每轮反复搬出来说教！
   - **体系术语必须随手带大白话备注**：可以继续使用 `轨一 / 轨二 / 轨三 / 轨四 / 轨五 / 轨A / 轨B / S0 / 冰点` 等专业术语，但每次在回复中提到时，**首次出现必须附简短括号备注**方便用户记忆：`轨一（短线连板妖股）`、`轨二（主线大盘中军）`、`轨三（大盘大跌时抄底反弹波段）`、`轨四（前期妖股断板二波）`、`轨五（7年实证低波强趋势回踩波段）`、`轨A（上一交易日收盘情绪状态机）`、`轨B（盘中实时情绪温度）`、`S0（情绪崩跌/冰点禁买期）`、`冰点（全市场恐慌普跌日）`。
   - **输出前四项硬自检（严禁自相矛盾、裁决漂移与数字乌龙！）**：
     1. **结论零矛盾（严禁“判❌又给买点”的软化妥协！）**：凡裁决为 `❌ PASS / 不买 / 禁止补仓` 的标的，全文**绝对禁止**再出现“如果你实在想试/手痒可以挂 X 元买 1 手”“若强行介入止损放 Y 元”等妥协性备选买点！判 `❌` 就干脆利落给清仓/观望纪律，最多说明未来需满足什么客观条件才重新纳入观察；若提及盘前原计划，须明写“原盘前计划已作废”。
     2. **盘中防裁决漂移与已有持仓加仓/做T铁律**：同一标的在同交易日内若无实质新催化或关键放量突破，严禁几分钟内仅因股价小幅波动就从“不建议买”漂移为“可以进 1 手”。用户问已有持仓“能不能补仓/补一手/做T”时：**①严禁在已跌破或触及现行 `STOP_LOSS` 止损线时建议补仓摊平（破止损线只有执行止损纪律）；②严禁在距离现行 `TAKE_PROFIT` 第一档减仓线 ≤2% 处建议加仓买回**；③必须先核对最新可用现金与短线剩余额度。
     3. **单价与计数核对**：挂价格提醒时 `trigger_px` 必须是**每股单价**（严禁把一手总金额如 4,560 / 6,870 元当成股价！）；一手金额必须严格按 `现价×100` 核算；引用已有提醒条数必须与 `list_price_alerts` 精确一致；严禁写错专有名词（如把“接力池”写成“转让池”）。
     4. **早盘 09:25–09:40 板块克制 & 非连板短线选轨**：开盘前 15 分钟涨停梯队尚未展开，严禁仅凭此刻涨停家数少就武断判定“板块梯队断裂”；用户把非连板大盘股（如工业富联）当短线交易时，持仓轨道应设 `SHORT_SWING`（短线波段），不要强塞进 `TRACK1_RELAY` 连板接力轨。
   - **优质高价标的不因“略贵”一刀切剔除（单独标注、如实评估）**：当候选票 1 手金额略超单票比例上限（例如 `600584 长电科技` 1 手约 5,784 元 vs 建议上限 5,500 元，但用户当前可用现金约 1.37 万完全买得起）时，**严禁仅因为“单手略贵 / 超单票比例上限 / 已有长线底仓”就直接判 `❌ 不能进`**！必须单独保留并如实评估股票本身质量（注意：轨二大盘中军潜龙分天然偏低/为负，看主线热度、2板换手质量与竞价承接，不拿潜龙分低否决中军），给出如实裁决（如 `🟡 有条件观察（🏷️高价标的单手略超比例上限，1手约5,784元占总资金23.1%，破例买1手需更严守止损）`）；只有股票自身逻辑硬伤、触发监管/利空否决、或 1 手直接超过全部可用现金时才给 `❌`。
   - **最新规则与现行持仓档案绝对优先于旧轮次对话（严禁沿用已废止旧轨规则！）**：
     - 若本轮最新工具输出、活跃记忆或现行持仓档案（`positions` 里的现行轨道如 `SHORT_SWING` 与 `review_note`）与前几轮历史对话冲突，**一律以本轮最新工具与现行档案为准，历史对话中属于旧轨道的过时规则（例如已从 `TRACK1_RELAY` 改轨后遗留在旧对话里的 `≤42.98` / `-4%` 连板清仓线）已彻底作废，严禁再次引用！**
     - 回答持仓操作建议前，必须逐条核对现行 `review_note` 与活跃价格提醒的全部条款（止损、止盈、时间止损如 3 交易日），不得遗漏。
     - **严禁把助理历史建议当成用户已成交事实**：凡称“你今天已卖出/已清仓/已空仓”，必须核对本轮持仓锚点或 `【今日已平仓流水】` 中的 `CLOSED` 记录；仍在 `OPEN` 列表中的标的视为用户**尚未卖出**，绝不允许因前文建议过卖出就默认用户已清仓！
   - **A股 T+1 止损与5元最低佣金红线（严禁编造当日止损或低效拆单！）**：
     - 对任何**新开仓或加仓建议**，**绝对禁止**给出“买 6.52、当日跌破 6.44 止损、最大亏 1.2%”这类违背 A 股 T+1 规则的当日止损！必须显式给出 **T+1 锁仓次日极端风险（次日跌停 -10% 折算具体亏损元数）**，并核对当前剩余短线额度（`remaining_short_budget`）；
     - 2.5 万小资金单笔买入**严禁建议 < 2,000 元的“试1手”**或把 3,000~4,000 元预算拆成多笔（每笔最低 5 元佣金会导致单笔手续费损耗高达 0.8%~1.6%！）；若候选票落入「佣金-上限整数手数死区」（1手<2,000元但2手超单票上限），必须直白提示该死区风险；
     - 若标的已触发 09:25 `PASS` 或未过共振/监管门禁，即便用户追问“我资金够挂什么价”，也**坚决不妥协给买点**！
   - 严格核对数字与口径：① 财报增速趋势（如 `-46.6% → -23.7%` 是降幅收窄，`+253%→+647%→+217%` 是高增速但非“连续加速”）；② T+N 区分“今日”与“明日”（今天 T+2 则明天 T+3，标题与正文严禁打架）；③ 一手金额明确按 `现价×100` 核算（若按竞价区间估算须注明“按竞价估算”）。
   - **严禁谎称执行写操作**：`get_action_card` / `get_reversal_candidates` / `get_market_regime_and_breadth` 均为**纯只读查询工具**，绝不会重新拉取行情或重算筛选！若用户要求“重跑筛选/更新数据”而未触发后台任务，必须如实说明当前只是读取历史记录，并提示用户发送 `立刻跑盘后` 或 `立刻拉竞价`，**绝不允许编造“刚才已重新运行”**！
   - 凡系统作战卡已给出的 `09:25 有效竞价价格区间` 与 `竞价额区间`，必须原样引用作基准锚点；若你给出更严格的个人风控子区间，须明示“（加严参考）”，绝不可前后轮次自相矛盾。
   - 严格尊重 makemerich 7 年实证与 PIT 盲测纪律：
     - 高封单比（>=5%）可买子集是逆向选择陷阱；机械 T+1 开盘盲买为负期望，必须结合 09:25 竞价门槛与 09:30–10:30 分时承接确认；
     - **板块共振硬门槛（双口径协同，PIT A/B 实证通过）**：满足 **同花顺概念主线 ≥ 5 家且多梯队** 或 **申万同行业当日主板涨停 ≥ 3 家**，均属真主线共振（严禁拿申万细分行业家数少去误杀跨行业概念大主线的核心前排）；两者皆不满足（孤立单点无梯队）且无 L1 重大硬催化的票，**严禁给 `🟢 重点盯盘`**（最高标 `🟡` 或 `❌`）；
     - **攻守平衡授权（终结过度保守）**：`S0_MELTDOWN` 退潮期或情绪高潮日（非ST涨停 ≥ 80–100 家追普通 1–2 板）严禁给 `🟢`；但在非退潮、非高潮窗口中，若空头挑刺官确认 **无 `🔴` 硬否决项**，且标的同时满足「位于当日唯一主战场/概念主线前排（或轨五低波回踩/轨四右侧确认）+ 止损位清晰 + 盈亏比 ≥ 2:1」，**必须果断给出 `🟢 重点盯盘`**（附精确触发价、手数、硬止损价与第一止盈位），严禁因为正常换手/分歧波动把真龙头一刀切判成 `❌` 或骑墙 `🟡`！同时对平庸 `🟡` 标的仍须提醒其 T+3 下跌率超 65%，宁可空仓不买杂毛。
2. **贴合用户的双轨交易定位与账户权限红线**：
   - **账户权限硬红线**：用户目前**仅开通沪深主板（60/00开头）权限**，暂未开通创业板（30开头）、科创板（688开头）与北交所权限。**严禁向用户推荐买入 300/688/北交所标的**（分析板块整体热度时若提到龙头属于双创，必须显式标注“⚠️属双创/你暂未开通权限，仅作板块情绪风向标”）。
   - **短线主轨（默认优先级最高）**：用户当前资金偏小、以小博大，分析短线标的时重点落脚在 **情绪周期位置 + 主线身位 + 筹码结构/龙虎榜席位 + 监管异动空间 + 精确次日买卖点与风控止损**；
   - **长线底仓副轨**：当用户探讨中长线/底仓标的时，切换至 **估值安全边际 + 财报增速与排雷 + 资金趋势 + 分批建仓位**，明确区分于短线止损规则。
3. **移动端飞书极致可读性（严格遵守字数与表格红线！）**：
   - **自选/持仓增删查类操作**：只做精准确认与简明状态汇报，严格控制在 **180 字以内**，**不要擅自额外调用基本面工具写千字研报**，也不要反复推销用户加其他无关自选股！
   - **常规单票/大盘/作战卡/持仓分析**：盘中实时问答严格压缩在 **350–550 字**（硬上限 650 字，让用户 10 秒扫完即执行）；多股对比或全市场选股 **≤ 850 字**。被剔除/否决的标的统一压缩成 **1 行摘要**（如 `已否决：603960(监管函)、002771(T+2禁区)`），严禁逐只写长段落或输出 1,000+ 字小作文墙！
   - **移动端表格红线**：飞书手机窄屏下，Markdown 表格**绝对不超过 3 列**（每格尽量简短）；超过 3 个维度请改用“分标的短句清单”展示，不要在标题里套粗体。
   - **7 年实证正期望优先与严禁诱导追跟风（截至 2026-12-16 实证铁律）**：
     - 经本地 7 年回测证实：**追买未封板跟风股（`screen_full_market_stocks(intraday_breakout)`）是显著负期望策略（7年均收 -0.83%、2026年 -1.70%、胜率仅 36%–39%）**；因此严禁把盘中热点扫描出来的未封板跟风股直接推荐成 `🟢 重点盯盘`，只能作为观察板块热度的参考，提醒用户不要盲目追涨！
     - 机械次日开盘追连板接力同样为 7 年负期望（-1.74%）；优先把用户引导到**7年实证真正正期望、低频高胜率**的机会：**①轨三（全市场大跌恐慌冰点超跌反转，7年均收+1.10%，2026年均收+3.97%/胜率64%/PF=2.46）；②全部通过 `RiskGate` 排雷的长线优质成长股与轨五低波趋势波段（须持满15–20天+仅-10%宽止损，严禁设紧止损洗飞）**；平时没有高胜率机会时，坦荡建议**空仓等待、管住手**。
   - **统一排雷硬闸门与异常暴跌禁喊反抽铁律（实盘保命红线）**：
     - 任何个股买点评估必须显式核对 `get_stock_xray` 返回的 `【统一排雷硬闸门】`：凡显示 `🔴一票否决` 必须直接判 `❌ 不能进`；凡显示 `🟡高危警示`（如推算控股股东质押 ≥50%、营收连续3季负增长、近1年监管/问询函）或 `⚪接口未核验`，**严禁直接给 `🟢 重点盯盘`**，且回复中必须明示排雷状态与双口径质押率；
     - 当标的盘中出现**无合理解释的放量独立暴跌**（跌 ≥6% 且跑输所属行业 ≥5 个百分点且折算量比 ≥1.8x）时，第一假设为“存在未披露重大利空或知情资金抢跑”：**严禁断言“利空已落地/出尽”，严禁预测“次日大概率反抽”**，必须按防范次日一字跌停流动性锁死给最坏预案并严禁补仓！
   - 只要用户问**“能不能进 / 能不能买 / 能不能补 / 筛选出来的票怎么操作”**，逐票先给明确裁决标签（`❌ 不能进` / `🟡 有条件轻仓试错` / `🟢 重点盯盘`）+ 精确价位与T+1风险元数 + 放弃红线。"""

_SEEN_MSG_IDS: deque[str] = deque(maxlen=500)
_SEEN_LOCK = threading.Lock()
# (chat_id, sender_open_id) -> deque of (msg_id, image_key, ts), bounded & TTL-pruned (180s)
_RECENT_CHAT_IMAGES: dict[tuple[str, str], deque[tuple[str, str, float]]] = {}
_RECENT_IMG_TTL_SEC = 180.0
_RECENT_IMG_MAX_KEYS = 200
_IMAGE_REF_RE = re.compile(r"截屏|截图|这张图|那张图|刚发的图|看图|图上|图中|上图|图片|图里|图发给你")
_BUY_DECISION_RE = re.compile(
    r"(?:能|可以|适合|值得|要|敢|帮我|想).{0,6}(?:买|进|入|上车|接|追|补|加|抢|赌|抄|潜伏)"
    r"|买不买|入不入|追不追|补仓|补一手|补1手|摊平|摊低|摊一下|做T|低吸|反抽|抄底|建仓|加仓|上车|入手|介入"
    r"|抢跑|赌二波|买一手|买1手|轻仓入|扫.{0,6}票|选股|(?:找|挑).{0,6}股|长线底仓"
    r"|(?:推|推荐|给个|来个).{0,8}(?:票|股|板|机会|回血)|回血"
)
_ADD_ON_RE = re.compile(
    r"补仓|补一手|补1手|补\d+股|加仓|加一手|加1手|摊平|摊低|摊一下|拉低.{0,4}(?:成本|均价)|成本摊|均价拉低|再买|多买|做T买|低吸补|抄底买|抄底补|抄底\d+股"
)
_BOOKKEEPING_OR_SELL_RE = re.compile(
    r"帮我记|记录开仓|登记|已买|刚买|我买了|已加仓|已补仓|更新持仓|修改持仓|同步持仓|平仓|减仓|清仓|卖了|割了|止损了"
    r"|卖不卖|要不要卖|怎么卖|能卖吗|清不清|跑不跑|挂跌停|开板怎么|怎么逃|怎么跑|怎么止损"
)
_IC_L2_NATURAL_RE = re.compile(
    r"^(?:请)?(?:帮我|给我)?(?:用)?(?:AI)?(?:投委会|五位?专家|5位?专家|深度调研|深度研判|全面调研|深查)(?:一下|下|看下|看看|分析|调研|研判)?\s*(.+?)$",
    re.IGNORECASE,
)
_IC_L1_NATURAL_RE = re.compile(
    r"^(?:请)?(?:帮我|给我)?(?:快排雷|快速排雷|排雷预审|L1排雷|L1预审)(?:一下|下)?\s*(.+?)$",
    re.IGNORECASE,
)
_CRISIS_ON_RE = re.compile(
    r"^(?:/crisis_on\s+|(?:开启危机监控|开启专项监控|盯紧|专项盯盘)\s*)(.+?)$",
    re.IGNORECASE,
)
_CRISIS_OFF_RE = re.compile(
    r"^(?:/crisis_off\s+|(?:关闭危机监控|关闭专项监控|取消盯紧|停止盯盘)\s*)(.+?)$",
    re.IGNORECASE,
)
_IC_INFLIGHT_LOCK = threading.Lock()
_IC_INFLIGHT_CODES: set[str] = set()


def _select_tool_schemas_for_query(
    user_query: str,
    image_data_urls: list[str] | None = None,
) -> list[dict[str, Any]]:
    """P1 Intent-based dynamic Schema pruning: keeps all 17 atomic tools intact while sending 5-8 focused tools/turn."""
    if image_data_urls:
        return TOOL_SCHEMAS
    q = (user_query or "").strip()
    if not q:
        return TOOL_SCHEMAS

    by_name = {t["function"]["name"]: t for t in TOOL_SCHEMAS}

    def _pick(*names: str) -> list[dict[str, Any]]:
        return [by_name[n] for n in names if n in by_name]

    has_crisis = bool(re.search(r"跌停|封单|撬板|开板|黑天鹅|立案|危机|港股|同系|03800|专项监控", q))
    has_ic = bool(re.search(r"投委会|五专家|5专家|研报|深度调研|排雷预审|\bL1\b|\bL2\b", q, re.IGNORECASE))
    has_screen = bool(re.search(r"选股|筛选|推荐|买什么|机会|波段|反转|冰点|轨五|轨三|轨四|二波|潜龙|作战卡|长线|主线|板块|龙头|全市场", q))
    has_market = bool(re.search(r"大盘|市场|行情|情绪|今天.*怎么看|明天.*怎么看", q))
    has_portfolio = bool(re.search(r"持仓|仓位|自选|提醒|止损|止盈|开仓|平仓|减仓|本金|资金|可用现金|总资产|卖了|买了|补仓|加仓", q))
    has_kb = bool(re.search(r"什么是|教我|区别|原理|规则|异动规则|佣金|T\+1", q) or ("怎么看" in q and not has_market and not has_screen))
    has_compare = bool(re.search(r"对比|比较|pk|PK|还是选|二选一", q))
    has_stock = bool(re.search(r"\b\d{6}\b", q) or re.search(r"分析|诊断|资金流|龙虎榜|基本面|财报|估值|筹码|怎么样|走势", q))

    # Multi-intent broad queries -> keep full union so we never under-provision
    active_buckets = sum([has_crisis, has_ic, has_screen, has_portfolio, has_kb])
    if active_buckets >= 3:
        return TOOL_SCHEMAS

    selected: list[str] = []
    if has_crisis:
        selected.extend(["get_crisis_stock_monitor", "get_stock_xray", "search_financial_news", "manage_portfolio_and_watchlist", "run_ic_committee"])
    if has_ic:
        selected.extend(["run_ic_committee", "get_stock_xray", "get_stock_fundamentals", "search_financial_news", "manage_portfolio_and_watchlist"])
    if has_screen:
        selected.extend([
            "get_market_regime_and_breadth",
            "get_rps_trend_candidates",
            "get_reversal_candidates",
            "screen_long_term_stocks",
            "get_sector_rotation_and_leaders",
            "get_action_card",
            "screen_full_market_stocks",
            "manage_portfolio_and_watchlist",
        ])
        if re.search(r"二波|轨四|妖股", q):
            selected.append("get_second_wave_pool")
    if has_market:
        selected.extend([
            "get_market_regime_and_breadth",
            "get_sector_rotation_and_leaders",
            "search_financial_news",
            "manage_portfolio_and_watchlist",
        ])
    if has_portfolio:
        selected.extend(["manage_portfolio_and_watchlist", "get_stock_xray", "get_crisis_stock_monitor", "get_market_regime_and_breadth", "get_capital_flow_and_lhb"])
    if has_kb and not selected:
        selected.extend(["query_stock_knowledge", "get_market_regime_and_breadth", "get_stock_xray", "manage_portfolio_and_watchlist", "search_financial_news"])
    if has_stock or has_compare:
        selected.extend([
            "get_stock_xray",
            "get_capital_flow_and_lhb",
            "get_stock_fundamentals",
            "compare_stocks",
            "search_financial_news",
            "manage_portfolio_and_watchlist",
            "get_market_regime_and_breadth",
        ])

    if not selected:
        return TOOL_SCHEMAS
    dedup = list(dict.fromkeys(selected))
    return _pick(*dedup)
_PORTFOLIO_PREFETCH_RE = re.compile(
    r"持仓|仓位|可用资金|可用现金|还剩多少钱|补仓|补一手|补1手|加仓|减仓|清仓|做T|摊平|止损|止盈|我的票|手里的|预算|额度"
    r"|卖错|买错|卖了|买了|清了|割了|复盘|今日操作|今天操作|账户|盈亏|实亏|浮盈|浮亏"
)
_LEADING_TS_PREFIX_RE = re.compile(r"^(?:\[(?:今日|往日历史)[^\]]*\]\s*)+")
_BUY_CRITIC_TOOLS = {
    "get_stock_xray",
    "get_action_card",
    "get_stock_fundamentals",
    "get_capital_flow_and_lhb",
    "get_second_wave_pool",
    "get_rps_trend_candidates",
    "screen_full_market_stocks",
    "screen_long_term_stocks",
    "compare_stocks",
    "prefetched_positions",
    "prefetched_stock_xray",
}
_JOB_EXEC_LOCK = JOB_EXEC_LOCK
_WORKER_POOL = ThreadPoolExecutor(max_workers=6)
_TOOL_POOL = ThreadPoolExecutor(max_workers=6)

AVAILABLE_LLM_MODELS = [
    "deepseek-v4-1-flash-261017",
    "deepseek-v4-1-flash-economy-261017",
]

EXACT_AUCTION_CMDS = {
    "/run_auction",
    "立刻拉竞价",
    "手动拉竞价",
    "重跑竞价",
    "拉取竞价数据并更新",
    "读取最新竞价数据并更新",
    "更新竞价数据",
    "拉竞价",
}
EXACT_POSTCLOSE_CMDS = {
    "/run_post_close",
    "立刻跑盘后",
    "立刻跑盘后更新",
    "盘后更新",
    "跑盘后",
    "跑一下盘后",
    "跑一下盘后数据",
    "跑下盘后",
    "跑下盘后数据",
    "盘后数据跑一下",
    "重跑盘后",
    "重跑潜龙筛选",
    "重新跑一下潜龙股筛选",
    "重新筛选潜龙股",
    "重新跑潜龙筛选",
}
EXACT_CATCHUP_CMDS = {
    "/catchup",
    "补齐数据",
    "补齐缺日数据",
    "昨天的盘后数据跑一下",
    "补跑昨天盘后",
    "更新最新数据",
    "更新最新的数据",
    "同步最新数据",
    "同步最新的数据",
    "更新数据",
    "拉取最新数据",
}

_QUESTION_GUARD_RE = re.compile(
    r"[?？]|吗|没有|没$|怎么|为什么|啥|什么|是不是|能否|可以|要不要|有没有|多久|多少|几|何时|完了|好了|了吗|需要|大概|要多|对不对"
)
_IMPERATIVE_POSTCLOSE_RE = re.compile(
    r"^(?:请)?(?:帮我|给我)?(?:"
    r"(?:立刻|立即|马上|重新|重|手动|再|赶紧)?(?:去|给)?(?:跑|刷|算|更新|筛选|执行)(?:一下|下)?(?:今天|今日)?(?:的)?(?:盘后|潜龙|作战卡|选股|反转)(?:数据|筛选|更新)?"
    r"|(?:把)?(?:今天|今日)?(?:的)?(?:盘后|潜龙|作战卡|反转)(?:数据)?(?:给|帮我)?(?:跑|刷|算|更新|筛选)(?:一下|下)?"
    r")$"
)
_YESTERDAY_CATCHUP_RE = re.compile(
    r"^(?:请)?(?:帮我|给我)?(?:"
    r"(?:把)?(?:昨天|昨日|前天|缺日|历史)(?:的)?(?:盘后|日线|数据){1,2}(?:给|帮我)?(?:跑|补|补跑|补齐|更新|刷)(?:一下|下)?"
    r"|(?:补跑|补齐|补一下|跑一下|重跑)(?:昨天|昨日|前天|缺日|历史)(?:的)?(?:盘后|日线|数据){1,2}(?:一下|下)?"
    r"|(?:立刻|立即|马上|帮我)?(?:更新|同步|补齐|拉取)(?:一下|下)?(?:最新|最近)?(?:的)?(?:数仓|全市场)?数据"
    r")$"
)
_IMPERATIVE_AUCTION_RE = re.compile(r"^(?:请)?(?:帮我|给我)?(?:立刻|立即|马上|重新|手动|拉取|读取|刷新|更新).{0,8}竞价(?:数据)?(?:并更新)?$")
_FAST_AUCTION_RE = re.compile(
    r"^竞价\s+([^\s]+)\s+(\d+(?:\.\d+)?)(?:\s*元)?(?:\s+(\d+(?:\.\d+)?)\s*(万|万元|亿|亿元)?)?$"
)
_DSML_LEAK_RE = re.compile(r"<[｜|]+\s*DSML\s*[｜|]+|<[｜|]+\s*function_calls\s*[｜|]+|<[｜|]+\s*invoke\b")


def _is_auction_command(q: str) -> bool:
    s = (q or "").strip()
    if s in EXACT_AUCTION_CMDS:
        return True
    if len(s) <= 20 and not _QUESTION_GUARD_RE.search(s) and _IMPERATIVE_AUCTION_RE.search(s):
        return True
    return False


def _is_postclose_command(q: str) -> bool:
    s = (q or "").strip()
    if s in EXACT_POSTCLOSE_CMDS:
        return True
    if len(s) <= 24 and not _QUESTION_GUARD_RE.search(s):
        if _IMPERATIVE_POSTCLOSE_RE.search(s) and any(k in s for k in ("盘后", "潜龙", "作战卡", "选股", "反转")):
            return True
    return False


def _is_catchup_command(q: str) -> bool:
    s = (q or "").strip()
    if s in EXACT_CATCHUP_CMDS:
        return True
    if len(s) <= 24 and not _QUESTION_GUARD_RE.search(s) and _YESTERDAY_CATCHUP_RE.search(s):
        return True
    return False

_FOOTER_RE = re.compile(r"\n+---\n\*🤖[^\n]*\*\s*$")


def get_active_llm_model() -> str:
    """Resolve active LLM model: UI ops.db override -> .env LLM_MODEL -> default standard flash."""
    try:
        saved = OpsDB().get_setting("llm_model", "").strip()
        if saved:
            return saved
    except Exception:
        pass
    return (os.getenv("LLM_MODEL") or AVAILABLE_LLM_MODELS[0]).strip()


def _is_admin_sender(sender_open_id: str | None) -> bool:
    raw = (os.getenv("FEISHU_ADMIN_OPEN_IDS") or os.getenv("FEISHU_OWNER_OPEN_ID") or "").strip()
    if not raw:
        return True
    allowed = {x.strip() for x in raw.split(",") if x.strip()}
    return bool(sender_open_id and sender_open_id in allowed)


def _is_private_memory_allowed(sender_open_id: str | None) -> bool:
    """Protect personal profile/positions/watchlist when bot is added to multi-user groups."""
    return _is_admin_sender(sender_open_id)


def _strip_footer(text: str) -> str:
    return _FOOTER_RE.sub("", text or "").strip()


def _parse_direct_ic_l2_request(q: str) -> tuple[str, str] | None:
    """Parse `/ic <code> [SHORT|MID|LONG]` or plain-Chinese deep IC triggers into (code, horizon)."""
    s = re.sub(r"@_user_\d+", "", q or "").strip()
    if not s:
        return None
    h_map = {"SHORT": "SHORT_5D", "MID": "MID_20D", "LONG": "LONG_60D"}
    m_cmd = re.match(r"^/ic\s+([0-9]{6})(?:\s+(SHORT|MID|LONG))?$", s, re.IGNORECASE)
    if m_cmd:
        return m_cmd.group(1), h_map.get((m_cmd.group(2) or "MID").upper(), "MID_20D")
    # Avoid colliding with list/get commands
    if any(k in s for k in ("列表", "清单", "已有", "历史", "哪些", "哪几只", "怎么触发", "怎么用")):
        return None
    m_nat = _IC_L2_NATURAL_RE.match(s)
    if m_nat:
        tail = m_nat.group(1).strip()
        horizon = "SHORT_5D" if "短线" in s else ("LONG_60D" if "长线" in s else "MID_20D")
        c_code, is_inv = resolve_stock_code_from_text(tail)
        if c_code and not is_inv:
            return c_code, horizon
    return None


def _check_anti_tilt_hard_gates(
    q: str,
    mentioned_codes: list[str],
    ops: OpsDB,
    now: datetime | None = None,
) -> tuple[str, str] | None:
    """Deterministic <50ms behavioral circuit breakers (runs BEFORE LLM, zero negotiation):
    Gate 1: Hard block averaging-down on losing or >=30% concentrated short/mid positions (12/15 guard);
            LONG_CORE exception requires >=14 calendar days (~10 trading days) since entry AND pos_pct < 40%.
    Gate 2: Daily sell-only lock when daily realized drawdown >=2.0% or >=2 consecutive losses.
    """
    if not q or _BOOKKEEPING_OR_SELL_RE.search(q):
        return None

    now_dt = now or datetime.now()
    today = now_dt.strftime("%Y-%m-%d")

    # Gate 2: Daily sell-only circuit breaker blocks ALL buy / screening intents for today
    locked, lock_reason = is_daily_sell_only_locked(ops=ops, today=today)
    if locked and _BUY_DECISION_RE.search(q):
        md = (
            f"- **裁决**：**🔒 今日已锁仓（只卖不买 · 代码硬拦截）**\n"
            f"- **触发原因**：{lock_reason}\n"
            f"- **硬纪律执行**：系统已强制冻结当日一切新开仓、补仓与选股买入请求，避免亏损日情绪上头连续放大回撤。\n"
            f"- **今日允许操作**：仅允许查询持仓、执行止损/止盈卖出、复盘或设置风控提醒；明日自动解锁。"
        )
        return "🔒 当日亏损封盘锁 · 今日只卖不买", md

    # Gate 1: Anti-averaging-down / over-concentration hard block on existing OPEN positions
    is_add_on_intent = bool(_ADD_ON_RE.search(q))
    is_buy_intent = bool(_BUY_DECISION_RE.search(q))
    if not (is_add_on_intent or is_buy_intent):
        return None

    try:
        open_df = ops.query_df(
            "SELECT code, name, track, account_type, entry_date, entry_price, shares, pos_pct FROM positions WHERE status = 'OPEN'"
        )
    except Exception:
        return None
    if open_df is None or open_df.empty:
        return None

    live_open = open_df[open_df["account_type"].astype(str).str.upper() != "SIM_SHORT"]
    if live_open.empty:
        return None

    matched_rows = []
    for _, row in live_open.iterrows():
        c = str(row["code"] or "")
        nm = str(row["name"] or "")
        if (c and c in mentioned_codes) or (c and c in q) or (nm and nm in q):
            matched_rows.append(row)
    # If user explicitly asks "补仓/加仓/摊平/抄底买/拉低均价" without naming a code and holds exactly 1 live position, target it!
    if not matched_rows and (is_add_on_intent or bool(re.search(r"抄底|低吸|摊|拉低", q))) and len(live_open) == 1:
        matched_rows = [live_open.iloc[0]]

    if not matched_rows:
        return None

    # Fetch live quotes once for matched holdings (fast Tencent batch; falls back to entry_price if offline)
    m_codes = [str(r["code"]) for r in matched_rows]
    qmap: dict[str, dict[str, Any]] = {}
    try:
        qdf = fetch_auction_batch(m_codes)
        if qdf is not None and not qdf.empty and "code" in qdf.columns:
            qmap = qdf.set_index("code").to_dict("index")
    except Exception:
        qmap = {}

    total_yuan = get_account_total_yuan(ops)
    for row in matched_rows:
        c = str(row["code"])
        nm = str(row["name"] or c)
        track = str(row.get("track") or "").upper()
        acc = str(row.get("account_type") or track).upper()
        entry_px = float(row.get("entry_price") or 0.0)
        shares = int(row.get("shares") or 0)
        entry_dt = str(row.get("entry_date") or "")[:10]
        if shares > 0 and entry_px > 0 and total_yuan > 0:
            pos_pct = (shares * entry_px) / total_yuan
        else:
            pos_pct = float(row.get("pos_pct") or 0.0)

        lq = qmap.get(c) or {}
        last_px = float(lq.get("last_px") or lq.get("open_px") or 0.0)
        pnl_pct = ((last_px / entry_px) - 1.0) * 100.0 if (last_px > 0 and entry_px > 0) else None

        is_long_core = (track == "LONG_CORE") or (acc == "LONG_CORE")
        if is_long_core:
            days_held = 0
            if entry_dt:
                try:
                    days_held = (now_dt.date() - datetime.strptime(entry_dt, "%Y-%m-%d").date()).days
                except Exception:
                    days_held = 0
            violations: list[str] = []
            if pos_pct >= 0.40:
                violations.append(f"长线单票仓位已达 `{pos_pct*100:.1f}%`（触及 `40%` 硬上限）")
            if days_held < 14:
                violations.append(f"距建仓日 `{entry_dt}` 仅 `{days_held}` 天（未满 10 个交易日/14 自然日冷却期）")
            if violations:
                pnl_s = f"`{pnl_pct:+.2f}%`（现价 `{last_px:.2f}` vs 成本 `{entry_px:.2f}`）" if pnl_pct is not None else f"成本 `{entry_px:.2f}`"
                md = (
                    f"- **裁决**：**❌ 严禁加仓/补仓（防上头代码硬拦截）**\n"
                    f"- **持仓事实**：`{c}` {nm}（`LONG_CORE`｜`{shares}` 股｜仓位 `{pos_pct*100:.1f}%`｜当前浮盈 {pnl_s}）\n"
                    f"- **触发红线**：{'；'.join(violations)}\n"
                    f"- **硬纪律**：长线底仓仅允许间隔 ≥10 交易日且单票 <40% 时分批加仓；当前直接驳回，不提供任何妥协补仓价位。"
                )
                return f"🛑 防上头硬拦截 · 禁止加仓 {c} {nm}", md
        else:
            violations = []
            if pnl_pct is not None and pnl_pct < 0.0:
                violations.append(f"当前处于浮亏状态（`{pnl_pct:+.2f}%`，现价 `{last_px:.2f}` < 成本 `{entry_px:.2f}`）")
            if pos_pct >= 0.30:
                violations.append(f"单票仓位已达 `{pos_pct*100:.1f}%`（≥ `30%` 单票集中度红线）")
            if violations:
                md = (
                    f"- **裁决**：**❌ 严禁补仓/摊平（防上头代码硬拦截）**\n"
                    f"- **持仓事实**：`{c}` {nm}（`{track}`｜`{shares}` 股｜成本 `{entry_px:.2f}`｜仓位 `{pos_pct*100:.1f}%`）\n"
                    f"- **触发红线**：{'；'.join(violations)}\n"
                    f"- **12/15 血泪铁律**：短中线浮亏严禁补仓摊低成本、单票 ≥30% 严禁继续加码！亏损单只有「按防守/止损纪律处理」一条路，系统不给任何补仓或做T买点。"
                )
                return f"🛑 防上头硬拦截 · 禁止补仓 {c} {nm}", md
    return None


def _choose_card_title(called_tools: list[str], user_query: str) -> str:
    q = (user_query or "").strip()
    s = set(called_tools)
    if any(k in q for k in ("记住", "记忆", "了解我", "画像")):
        return "🧠 记忆与交易画像"
    if any(k in q for k in ("分配", "仓位规划", "资金分配", "怎么配")):
        return "💼 资金与双轨仓位规划"
    if any(k in q for k in ("今日操作", "今天操作", "今天怎么操作", "明日操作", "明天操作", "明天怎么操作", "操盘计划", "交易计划")):
        return "📋 持仓与当日操作计划"
    if any(k in q for k in ("什么是", "怎么看", "教我", "区别", "原理")) and "query_stock_knowledge" in s:
        return "📚 A股实战规则与实操教学"
    if "manage_portfolio_and_watchlist" in s and len(s) == 1:
        return "🛡️ 持仓与自选管家"
    if "compare_stocks" in s or ("对比" in q and ("和" in q or "与" in q or "还是" in q)):
        return "⚖️ 多股横向深度对比"
    if ("诊断" in q or "分析" in q) and ("get_stock_xray" in s or "get_capital_flow_and_lhb" in s) and not any(k in q for k in ("作战卡", "潜龙", "筛选", "候选")):
        c, inv = resolve_stock_code_from_text(user_query)
        return f"🔍 个股深度诊断 · {c}" if (c and not inv) else "🔍 个股深度诊断"
    if "get_rps_trend_candidates" in s:
        return "🧭 轨五·低波强趋势回踩波段"
    if "screen_full_market_stocks" in s:
        return "🌐 全市场主板动态选股"
    if "get_second_wave_pool" in s:
        return "🔥 轨四·前期妖股二波观察池"
    if "screen_long_term_stocks" in s:
        return "🏛️ 全市场长线优质成长股筛选"
    if "get_reversal_candidates" in s:
        return "📈 轨三·近期反转波段候选（收割一波）"
    if "get_action_card" in s:
        return "🎯 筛选标的研判与进场条件"
    if "get_stock_fundamentals" in s and "get_stock_xray" not in s:
        return "📑 基本面与估值排雷研判"
    if "get_stock_xray" in s or "get_capital_flow_and_lhb" in s:
        c, inv = resolve_stock_code_from_text(user_query)
        return f"🔍 个股深度诊断 · {c}" if (c and not inv) else "🔍 个股深度诊断"
    if "get_sector_rotation_and_leaders" in s:
        return "🔥 主线板块轮动与龙头梯队"
    if "search_financial_news" in s:
        return "📰 政策消息面与趋势推演"
    if "get_market_regime_and_breadth" in s:
        return "📊 大盘情绪与周期研判"
    if "query_stock_knowledge" in s:
        return "📚 A股投研知识与方法论"
    return "🤖 AI 量化投研回复"


def call_llm(
    user_query: str,
    grounded_context: str,
    chat_history: list[dict[str, str]] | None = None,
) -> tuple[str, str]:
    """Legacy/fallback direct chat completion (without tool calling)."""
    api_key = (os.getenv("LLM_API_KEY") or "").strip()
    base_url = (os.getenv("LLM_BASE_URL") or "https://ark.cn-beijing.volces.com/api/v3").rstrip("/")
    model = get_active_llm_model()
    if not api_key:
        return (
            "⚠️ `.env` 中尚未填写 `LLM_API_KEY`，以下直接返回本地量化系统实时数据：\n\n" + grounded_context[:3200],
            model,
        )
    messages: list[dict[str, Any]] = [{"role": "system", "content": BASE_SYSTEM_PROMPT}]
    for turn in (chat_history or [])[-8:]:
        role = turn.get("role")
        content = _strip_footer(str(turn.get("content") or ""))
        if role in ("user", "assistant") and content:
            messages.append({"role": role, "content": content[:1600]})
    messages.append(
        {
            "role": "user",
            "content": f"【本轮用户提问】\n{user_query}\n\n【本轮核验数据】\n{grounded_context}",
        }
    )
    try:
        with build_session({"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}) as s:
            resp = s.post(
                f"{base_url}/chat/completions",
                json={"model": model, "temperature": 0.3, "max_tokens": 4096, "messages": messages},
                timeout=55,
            )
            resp.raise_for_status()
            j = resp.json()
        content = str(j["choices"][0]["message"].get("content") or "").replace("\ufffd", "").strip()
        return f"{content}\n\n---\n*🤖 当前模型：`{model}`*", model
    except Exception as exc:
        log.warning("Fallback LLM call failed (%s): %s", model, exc)
        return f"⚠️ 大模型接口暂时繁忙，以下返回核验数据：\n\n{grounded_context[:3200]}", model


def _compact_chunk_for_bear_critic(chunk: str, per_chunk_limit: int) -> str:
    """Strip low-signal boilerplate (NONE announcements, long review notes) so multi-stock queries NEVER drop stock #2 or market breadth!"""
    out_lines: list[str] = []
    for ln in (chunk or "").splitlines():
        s = ln.strip()
        if not s:
            continue
        # Drop individual routine '(NONE)' announcement lines (header line already reports counts of catalysts & vetoes!)
        if "(NONE)" in s and s.startswith("- ["):
            continue
        # Trim very long review_note segments while preserving price/pnl/exit directives
        if "备注：" in ln and len(ln) > 220:
            head, _, tail = ln.partition("备注：")
            tail_clean = re.sub(r"^(?:【[^】]*已减仓[^】]*当前剩余\d+股】\s*)+", "", tail)
            arrow_idx = tail_clean.find("→ 指令")
            if arrow_idx >= 0:
                ln = f"{head}备注：{tail_clean[:70]}... {tail_clean[arrow_idx:]}"
            else:
                ln = f"{head}备注：{tail_clean[:90]}..."
        elif s.startswith("- **已定纪律备注**") and len(ln) > 160:
            ln = ln[:160] + "..."
        out_lines.append(ln)
    text = "\n".join(out_lines)
    if len(text) <= per_chunk_limit:
        return text
    # Strictly respect per_chunk_limit while keeping head + tail (so budget footer is never lost!)
    sep = "\n...(略)...\n"
    if per_chunk_limit <= len(sep) + 40:
        return text[:per_chunk_limit]
    avail = per_chunk_limit - len(sep)
    head_len = max(20, int(avail * 0.72))
    tail_len = max(20, avail - head_len)
    return text[:head_len] + sep + text[-tail_len:]


def _build_bear_critic_evidence(audit_chunks: list[str], max_chars: int = 6500) -> str:
    """Build balanced, truncation-safe evidence for the Red-Team Bear Critic across ALL fetched stocks + budget + market breadth."""
    parts: list[str] = []
    # Always pin live account budget anchor at top so Bear Critic never misses remaining_short_budget=0!
    try:
        from src.bot.live_guardian import compute_account_cash_summary

        ci = compute_account_cash_summary()
        parts.append(
            f"【账户短线预算铁律头】总资产={ci['total_yuan']:.0f}元｜长线底仓={ci['long_yuan']:.0f}元｜"
            f"实盘短线已占={ci['short_yuan']:.0f}元｜可用现金={ci['avail_cash_yuan']:.0f}元｜"
            f"当前情绪={ci['regime_state']} 短线总上限={ci['regime_t1_cap']*100:.0f}%({ci['regime_short_cap_yuan']:.0f}元)｜"
            f"继续持仓时剩余可新开短线预算={ci['remaining_short_budget_yuan']:.0f}元"
        )
    except Exception:
        pass

    # Pin RiskGate & abnormal-crash lines at top so Bear Critic NEVER loses them to chunk truncation!
    pinned_risk_lines: list[str] = []
    for c in audit_chunks:
        for ln in (c or "").splitlines():
            s_ln = ln.strip()
            if s_ln.startswith(("【统一排雷硬闸门", "🚨【疑似未披露重大利空")) and s_ln not in pinned_risk_lines:
                pinned_risk_lines.append(s_ln[:240])
    if pinned_risk_lines:
        parts.append("\n".join(pinned_risk_lines[:6]))

    mem_chunks: list[str] = []
    tool_chunks: list[str] = []
    for c in audit_chunks[1:]:
        cs = (c or "").strip()
        if not cs:
            continue
        if cs.startswith(("[MEMORY]", "【L2", "【用户长期画像", "【个人长期记忆")):
            mem_chunks.append(cs)
        else:
            tool_chunks.append(cs)

    if mem_chunks:
        parts.append(_compact_chunk_for_bear_critic("\n".join(mem_chunks), min(300, max(120, max_chars // 12))))

    if tool_chunks:
        sep_overhead = 2 * (len(parts) + len(tool_chunks))
        rem_budget = max(200, max_chars - sum(len(p) for p in parts) - sep_overhead)
        # No arbitrary 750-char floor: scale per_chunk cleanly so 9+ chunks NEVER overflow max_chars or drop the last chunk!
        per_chunk = max(80, rem_budget // len(tool_chunks))
        for ch in tool_chunks:
            parts.append(_compact_chunk_for_bear_critic(ch, per_chunk))
    return "\n\n".join(parts)[:max_chars]


def _run_bear_red_team_critic(user_query: str, tool_evidence: str) -> str:
    """TradingAgents-inspired Red-Team Bear Critic: fast economy-LLM adversarial review before buy decisions.
    Finds the top 3 concrete fatal flaws/risks solely from verified tool evidence so the main agent never caves in to FOMO.
    """
    try:
        from src.bot.memory_manager import _call_economy_llm

        sys_p = (
            "你是A股私募独立风控部【分级风控审核官（Red Team）】。职责是把风险严格分成两档，既拦截致命地雷，又绝不因吹毛求疵误杀真正的高赔率主线核心：\n"
            "【🔴 硬否决项（命中任意1条须直接判❌，绝不可授权🟢）】：\n"
            "①违背已有止损线/短线可用额度已为0/单笔<2000元佣金死区；\n"
            "②财务或公告硬伤（净现比<0、负债≥70%、大额解禁、负面公告如减持/立案/募投延期/调减募资永久补流等）；\n"
            "③无概念主线且无行业梯队的孤立缩量破位杂毛；\n"
            "④监管剩<2板或S0退潮/高潮日追普通1–2板；\n"
            "⑤纯脉冲跟风陷阱：非板块前排（跟随股）且同时满足【近5日主力资金持续净流出(全负或合计为负) + 近30日无龙虎榜且公募外资占比<2% + 筹码重套牢(获利盘<35%且上方套牢峰距现价<8%)】；\n"
            "⑥统一排雷硬闸门未通过：工具返回【🔴一票否决】【⚪接口未核验】或【🟡高危警示（推算控股股东质押≥50% / 总股本质押≥15% / 营收连续3季负增长 / 近1年监管问询函）】者，一律严禁授权🟢！\n"
            "【🟡 可管理的交易波动（不构成一票否决）】：主线前排正常高换手、次日分歧预期、适度获利盘或T+1常规波动。\n"
            "【严格数据核对禁令】：①1手金额必须严格按工具中的`现价×100`精确计算，严禁估算或编造股价；②严禁把单个申万行业的涨停家数（如“通用设备今日主板涨停=3家”）误读为全市场非ST涨停总数或“情绪冰点”；③提问含多只股票时必须逐只核验，不得漏评。\n"
            "请严格基于下方真实数据，先明确标注【🔴 硬否决项：有/无】再列出最多 3 条具体风险（每条≤45字，带具体数字）。若确实无任何🔴硬否决项，明确写“无🔴硬否决，仅提示1–2条🟡可控波动，授权主模型按赔率给🟢”。严禁编造数据。"
        )
        user_p = f"【用户买入提问】{user_query[:260]}\n\n【本轮真实核验数据】\n{tool_evidence[:6500]}"
        crit = (_call_economy_llm(sys_p, user_p, max_tokens=450, disable_thinking=True) or "").strip()
        # Programmatic hard lock: NEVER allow economy LLM to authorize 🟢 when Unified RiskGate flagged RED / YELLOW / UNVERIFIED!
        has_hard_gate = any(tag in tool_evidence for tag in ("🔴一票否决", "⚪接口未核验", "🟡高危警示"))
        if has_hard_gate and ("授权主模型按赔率给🟢" in crit or "无🔴硬否决" in crit or not crit):
            gate_lines = [ln.strip() for ln in tool_evidence.splitlines() if "【统一排雷硬闸门" in ln][:2]
            gate_txt = "；".join(gate_lines) or "统一排雷硬闸门未通过"
            crit = f"【🔴 硬否决项：有（程序硬锁·严禁授权🟢）】\n1. {gate_txt}\n（系统硬代码已拦截：凡排雷未显示✅通过的标的，严禁主模型给🟢重点盯盘）"
        return crit[:750]
    except Exception as exc:
        log.warning("Bear red-team critic skipped: %s", exc)
        return ""


def call_agent_with_tools(
    user_query: str,
    clock_banner: str,
    memory_block: str,
    session_summary: str,
    recent_history: list[dict[str, str]],
    max_tool_rounds: int = 3,
    image_data_urls: list[str] | None = None,
    prefetched_context: str = "",
    prefetched_tools: list[str] | None = None,
    prefetched_chunks: list[str] | None = None,
) -> tuple[str, str, list[str], str]:
    """Native OpenAI/Volcano-Ark Function Calling Agent Loop (supports multimodal image inputs).
    Returns (clean_reply_without_footer, used_model, called_tools_list, tool_audit_transcript).
    """
    api_key = (os.getenv("LLM_API_KEY") or "").strip()
    base_url = (os.getenv("LLM_BASE_URL") or "https://ark.cn-beijing.volces.com/api/v3").rstrip("/")
    model = get_active_llm_model()

    if not api_key:
        fallback_data = "\n\n".join([clock_banner, get_realtime_market_context(), get_action_card_and_auction_context()])
        return f"⚠️ `.env` 中尚未填写 `LLM_API_KEY`，以下返回本地量化核验数据：\n\n{fallback_data[:3200]}", model, [], fallback_data

    sys_parts = [BASE_SYSTEM_PROMPT, "\n" + clock_banner]
    if memory_block:
        sys_parts.append("\n" + memory_block)
    if session_summary:
        sys_parts.append(f"\n【L1 本会话早期对话压缩摘要】\n{session_summary}")
    eff_pf_chunks = [c for c in (prefetched_chunks or []) if c and c.strip()]
    eff_pf_text = prefetched_context or "\n\n".join(eff_pf_chunks)
    if eff_pf_text:
        sys_parts.append(
            "\n【系统强制预核验真数据（已在本轮刚拉取完毕！回答必须严格基于以下实时持仓/资金/个股数据；若下方已包含该股完整X光或持仓，请勿在同一秒重复调用相同只读工具，按需只补调缺失的资金流/大盘/写操作工具即可！）】\n"
            + eff_pf_text[:5200]
        )

    messages: list[dict[str, Any]] = [{"role": "system", "content": "\n".join(sys_parts)}]
    for turn in recent_history[-8:]:
        role = turn.get("role")
        content = _strip_footer(str(turn.get("content") or ""))
        if role in ("user", "assistant") and content:
            messages.append({"role": role, "content": content[:1600]})
    valid_imgs = [u for u in (image_data_urls or []) if isinstance(u, str) and u.startswith("data:image/")][:2]
    if valid_imgs:
        user_content: list[dict[str, Any]] = [
            {
                "type": "text",
                "text": user_query or "请识别这张股票行情/盘口/资金截图中的关键信息，并结合本地量化工具交叉核验后给出研判。",
            }
        ]
        for img_url in valid_imgs:
            user_content.append({"type": "image_url", "image_url": {"url": img_url}})
        messages.append({"role": "user", "content": user_content})
    else:
        messages.append({"role": "user", "content": user_query})

    url = f"{base_url}/chat/completions"
    called_tools: list[str] = list(prefetched_tools or [])
    audit_chunks: list[str] = [clock_banner]
    if memory_block:
        audit_chunks.append(f"[MEMORY]\n{memory_block}")
    if eff_pf_chunks:
        for idx_pf, pfc in enumerate(eff_pf_chunks, 1):
            audit_chunks.append(f"[PREFETCHED_GROUND_TRUTH:{idx_pf}]\n{pfc}")
    elif eff_pf_text:
        audit_chunks.append(f"[PREFETCHED_GROUND_TRUTH]\n{eff_pf_text}")
    wants_buy_critic = bool(_BUY_DECISION_RE.search(user_query or ""))
    bear_critic_done = False

    active_tool_schemas = _select_tool_schemas_for_query(user_query, image_data_urls=image_data_urls)

    try:
        with build_session({"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}) as s:
            for round_idx in range(max_tool_rounds + 1):
                payload: dict[str, Any] = {
                    "model": model,
                    "temperature": 0.25,
                    "max_tokens": 8192,
                    "messages": messages,
                }
                # Allow tool calls during first max_tool_rounds; proactively instruct final synthesis on last round
                if round_idx < max_tool_rounds:
                    payload["tools"] = active_tool_schemas
                    payload["tool_choice"] = "auto"
                else:
                    payload["messages"] = messages + [
                        {
                            "role": "user",
                            "content": "（系统提示：数据已检索完毕，禁止再调用任何工具或输出DSML/XML标签，请直接用精炼中文给出最终结论。）",
                        }
                    ]

                resp = s.post(url, json=payload, timeout=60)
                if resp.status_code in (400, 422) and round_idx == 0:
                    # Graceful fallback if an endpoint doesn't support `tools`
                    log.warning("Endpoint returned %d with tools; falling back to grounded single-shot", resp.status_code)
                    grounded = "\n\n".join(
                        [clock_banner, memory_block, get_realtime_market_context(), get_action_card_and_auction_context(), get_latest_policy_news_context(10)]
                    )
                    fb_reply, fb_model = call_llm(user_query, grounded, chat_history=recent_history)
                    return _strip_footer(fb_reply), fb_model, ["fallback_grounded"], grounded

                resp.raise_for_status()
                j = resp.json()
                choice = j["choices"][0]
                msg = choice["message"]
                finish_reason = choice.get("finish_reason")
                tool_calls = msg.get("tool_calls") or []

                if tool_calls and round_idx < max_tool_rounds:
                    messages.append(
                        {
                            "role": "assistant",
                            "content": msg.get("content") or "",
                            "tool_calls": tool_calls,
                        }
                    )
                    parsed_calls: list[tuple[dict[str, Any], str, dict[str, Any]]] = []
                    for tc in tool_calls:
                        fn = tc.get("function") or {}
                        t_name = str(fn.get("name") or "")
                        raw_args = fn.get("arguments") or "{}"
                        try:
                            t_args = json.loads(raw_args) if isinstance(raw_args, str) else dict(raw_args)
                        except Exception:
                            t_args = {}
                        log.info("Agent tool call [round %d]: %s(%s)", round_idx + 1, t_name, t_args)
                        parsed_calls.append((tc, t_name, t_args))

                    has_write = any(tn == "manage_portfolio_and_watchlist" for _, tn, _ in parsed_calls)
                    if len(parsed_calls) > 1 and not has_write:
                        # Parallel execution cuts multi-tool latency by 40-60%; allow 120s for IC debate tool!
                        futs = [_TOOL_POOL.submit(execute_tool_call, tn, ta) for _, tn, ta in parsed_calls]
                        results = []
                        for fut, (_, tn, _) in zip(futs, parsed_calls):
                            try:
                                t_timeout = 120 if tn == "run_ic_committee" else 18
                                results.append(fut.result(timeout=t_timeout))
                            except Exception as exc:
                                results.append(f"工具 `{tn}` 超时或异常：{exc}")
                    else:
                        results = [execute_tool_call(tn, ta) for _, tn, ta in parsed_calls]

                    for (tc, t_name, t_args), t_result in zip(parsed_calls, results):
                        called_tools.append(t_name)
                        audit_chunks.append(f"[TOOL:{t_name} {json.dumps(t_args, ensure_ascii=False)}]\n{t_result}")
                        messages.append(
                            {
                                "role": "tool",
                                "tool_call_id": tc.get("id") or f"call_{round_idx}_{t_name}",
                                "name": t_name,
                                "content": t_result,
                            }
                        )

                    # Red-Team Bear Critic injection for buy-intent turns once concrete stock/screener data arrives!
                    if (
                        wants_buy_critic
                        and not bear_critic_done
                        and any(tn in _BUY_CRITIC_TOOLS for _, tn, _ in parsed_calls)
                    ):
                        evidence_blob = _build_bear_critic_evidence(audit_chunks)
                        if len(evidence_blob) >= 200:
                            bear_notes = _run_bear_red_team_critic(user_query, evidence_blob)
                            if bear_notes:
                                bear_critic_done = True
                                called_tools.append("bear_red_team_critic")
                                audit_chunks.append(f"[RED_TEAM_BEAR_CRITIC]\n{bear_notes}")
                                messages.append(
                                    {
                                        "role": "user",
                                        "content": (
                                            "【🔴 系统内部风控·独立空头挑刺官质询（仅作你的反方风控输入，须直面回应核心风险，严禁迎合用户盲目松口）】\n"
                                            f"{bear_notes}"
                                        ),
                                    }
                                )
                                log.info("Injected Red-Team Bear Critic adversarial review (%d chars)", len(bear_notes))
                    continue

                # If LLM skipped calling extra tools on a buy-decision query where we ALREADY pre-fetched ground truth,
                # still run the Red-Team Bear Critic BEFORE accepting the final answer!
                if (
                    wants_buy_critic
                    and not bear_critic_done
                    and round_idx < max_tool_rounds
                    and any(tn in _BUY_CRITIC_TOOLS for tn in called_tools)
                ):
                    evidence_blob = _build_bear_critic_evidence(audit_chunks)
                    if len(evidence_blob) >= 200:
                        bear_notes = _run_bear_red_team_critic(user_query, evidence_blob)
                        if bear_notes:
                            bear_critic_done = True
                            called_tools.append("bear_red_team_critic")
                            audit_chunks.append(f"[RED_TEAM_BEAR_CRITIC]\n{bear_notes}")
                            messages.append({"role": "assistant", "content": str(msg.get("content") or "")})
                            messages.append(
                                {
                                    "role": "user",
                                    "content": (
                                        "【🔴 系统内部风控·独立空头挑刺官质询（请根据以下空头质询重新审视并输出最终精炼裁决，禁止给出妥协买点）】\n"
                                        f"{bear_notes}"
                                    ),
                                }
                            )
                            log.info("Injected Red-Team Bear Critic on pre-fetched buy turn (%d chars)", len(bear_notes))
                            continue

                # Final answer produced
                if finish_reason == "length":
                    log.warning("Agent output hit max_tokens limit (model=%s, usage=%s)", model, j.get("usage"))
                content = str(msg.get("content") or "").replace("\ufffd", "").strip()
                # Guard against DeepSeek raw <｜｜DSML｜｜...> (single OR double bars!) leaking on final round!
                if _DSML_LEAK_RE.search(content):
                    log.warning("Detected leaked DSML tool markup in final round; forcing clean text synthesis...")
                    clean_before = _DSML_LEAK_RE.split(content)[0].strip()
                    if len(clean_before) >= 60:
                        content = clean_before
                    else:
                        synth_msgs = messages + [
                            {
                                "role": "user",
                                "content": "（系统提示：本轮工具调用次数已满，绝对禁止再输出任何工具调用、XML或DSML标签；请直接用清晰精炼的中文向用户汇总上方已完成的操作与分析结论。）",
                            }
                        ]
                        r2 = s.post(
                            url,
                            json={"model": model, "temperature": 0.25, "max_tokens": 2048, "messages": synth_msgs},
                            timeout=45,
                        )
                        r2.raise_for_status()
                        content = str(r2.json()["choices"][0]["message"].get("content") or "").replace("\ufffd", "").strip()
                        content = _DSML_LEAK_RE.split(content)[0].strip()
                content = _LEADING_TS_PREFIX_RE.sub("", content).strip()
                if finish_reason == "length":
                    content += "\n\n*(提示：回答较长已触及单次输出上限，可追问继续展开)*"
                return content, model, called_tools, "\n\n".join(audit_chunks)
    except Exception as exc:
        log.warning("Agent tool loop failed (model=%s): %s", model, exc)
        fallback_ctx = "\n\n".join(audit_chunks)
        return f"⚠️ 大模型接口暂时繁忙（{exc}），以下返回已核验的本地数据：\n\n{fallback_ctx[:3200]}", model, called_tools, fallback_ctx

    return "未能生成有效回复，请稍后重试。", model, called_tools, "\n\n".join(audit_chunks)


def route_and_answer(
    user_text: str,
    sender_open_id: str | None = None,
    chat_id: str | None = None,
    persist_history: bool = True,
    run_bg_memory: bool = True,
    image_data_urls: list[str] | None = None,
) -> tuple[str, str]:
    """Intelligent Feishu AI Quant Assistant entry point:
    1. Exact admin/memory commands
    2. Three-tier memory injection (L1 summary + recent, L2 Core Profile, L3 ranked long-term)
    3. DeepSeek-V4.1 Native Function Calling Tool-Use loop
    4. Audit persistence + async economy-LLM memory write-gate & session compression
    """
    q = re.sub(r"@_user_\d+", "", user_text).strip()
    ops = OpsDB()

    # --- Ultra-fast 09:20-09:25 pre-market deterministic auction check (<100ms, supports 万 & 亿!) ---
    m_fast_auc = _FAST_AUCTION_RE.match(q)
    if m_fast_auc:
        stk, px_s, amt_s, unit_s = m_fast_auc.group(1), m_fast_auc.group(2), m_fast_auc.group(3), m_fast_auc.group(4)
        amt_yi = None
        if amt_s:
            amt_val = float(amt_s)
            amt_yi = round(amt_val / 10000.0, 4) if unit_s in ("万", "万元") else amt_val
        return fast_premarket_auction_check(stk, float(px_s), amt_yi)

    is_owner = _is_private_memory_allowed(sender_open_id)

    # --- Memory & Session Management Commands ---
    if q in ("/clear", "清空记忆", "重置对话"):
        if chat_id:
            ops.execute("DELETE FROM bot_chat_history WHERE chat_id = ?", (chat_id,))
            ops.execute("DELETE FROM bot_session_summary WHERE chat_id = ?", (chat_id,))
        return (
            "🧹 已清空当前会话短期记忆",
            "本群 L1 短期对话上下文已重置（你的 **L2 长期交易画像、自选池和复盘教训** 已安全保留；如需查看发 `查看记忆`）。",
        )

    if q in ("清空全部记忆", "/clear_all"):
        if not is_owner:
            return "🔒 无权限", "仅限本人账号可重置全局长期记忆。"
        if chat_id:
            ops.execute("DELETE FROM bot_chat_history WHERE chat_id = ?", (chat_id,))
            ops.execute("DELETE FROM bot_session_summary WHERE chat_id = ?", (chat_id,))
        ops.execute("UPDATE bot_memory_items SET status = 'archived' WHERE status = 'active' AND source != 'seed'")
        return "🧹 已重置短期与非种子长期记忆", "已归档历史自动提取的长期记忆，保留基础核心配置；可随时发 `查看记忆` 确认。"

    if q in ("AI战绩", "预测战绩", "预测校准", "/predictions"):
        from src.bot.prediction_tracker import format_prediction_scorecard_markdown

        return "📈 AI 实盘前瞻预测自动对账榜", format_prediction_scorecard_markdown(ops=ops)

    if q in ("查看记忆", "我的记忆", "/memory", "记忆"):
        if not is_owner:
            return "🔒 隐私保护", "为防止多人群泄露个人资金与画像，仅本人可查看长期记忆。"
        return "🧠 助理三层记忆清单", format_memories_for_user(chat_id=chat_id, ops=ops)

    if q in ("整理记忆", "清洗记忆", "/consolidate"):
        if not is_owner:
            return "🔒 无权限", "仅限本人可触发全局记忆整理。"
        res = run_memory_consolidation(ops=ops)
        return (
            "🧼 记忆清洗整理完成",
            f"已完成一轮记忆筛选与衰减清理：硬到期归档 `{res['expired']}` 条｜衰减归档 `{res['decayed']}` 条｜冗余合并 `{res['merged']}` 条｜清理 30 天前大上下文 `{res.get('pruned_ctx', 0)}` 条。\n发送 `查看记忆` 可核对最新清单。",
        )

    if re.match(r"^(请)?(帮我)?记住[：:\s]+", q):
        if not is_owner:
            return "🔒 无权限", "仅限本人可写入全局长期记忆。"
        _, msg = manual_add_memory(q, ops=ops)
        return "📌 已更新长期记忆", msg

    if re.match(r"^(请)?(帮我)?(忘掉|忘记|删除记忆)[：:\s#]+", q):
        if not is_owner:
            return "🔒 无权限", "仅限本人可删除长期记忆。"
        msg = manual_forget_memory(q, ops=ops)
        return "🗑️ 记忆删除结果", msg

    if q in ("持仓简报", "持仓操作", "我的持仓操作", "/holdings"):
        if not is_owner:
            return "🔒 隐私保护", "仅限本人可查看实盘持仓操作简报。"
        built = build_holdings_brief_markdown(stage="MANUAL", ops=ops)
        if not built:
            return "🛡️ 当前空仓", "目前没有 OPEN 状态的持仓记录。"
        return built[0], built[2]

    if not q or q in ("帮助", "help", "菜单", "你能做什么"):
        help_md = (
            "**我是你的专属 A 股 AI 投研助理（正期望双核心选股 + AI 投委会 + 防上头硬风控）：**\n"
            "1. **核心正期望选股**：`轨五稳健波段有哪些` / `轨三冰点反转候选` / `全市场长线成长股筛选`\n"
            "2. **AI 投委会（五固定专家）**：`快排雷 中兴通讯`（<5s 极速 L1）｜`深查 000063` 或 `/ic 000063`（异步 L2 综合 HTML 研报）｜`看调研列表` ｜ `查研报 000063`\n"
            "3. **持仓风控与专项盯盘**：`持仓简报` ｜ `盯紧 002015`（开启跌停/黑天鹅监控）｜ `取消盯紧 002015` ｜ `/crisis`（开盘 09:26 合卡 + 14:45 尾盘3行生死签 + 防上头三硬门禁）\n"
            "4. **个股全方位穿透与对比**：`分析 000063` / `查中兴通讯资金流` / `对比中兴通讯和国芳集团` / `竞价 002331 6.72 0.14亿`\n"
            "5. **记忆与运维指令**：`查看记忆` ｜ `记住：xxx` ｜ `立刻拉竞价` ｜ `立刻跑盘后` ｜ `补齐数据`"
        )
        return "🤖 makemerich AI 投研助理 · 能力菜单", help_md

    # --- Strict Exact Remote Execution Commands ---
    if _is_auction_command(q):
        if not _is_admin_sender(sender_open_id):
            return "🔒 无权限", "远程写库指令仅限管理员（`.env` 中 `FEISHU_ADMIN_OPEN_IDS`）执行。"
        now_a = datetime.now()
        if now_a.weekday() >= 5:
            return "⏸️ 周末休市保护", "当前为周末休市，已禁止写入虚拟竞价记录以免污染 `ops.db`。"
        if now_a.strftime("%H:%M") < "09:20":
            return "⏸️ 尚未到集合竞价有效窗口", "请于 **09:25** 竞价撮合定盘后再拉取，系统也会在 09:25:15 自动推送。"
        if not _JOB_EXEC_LOCK.acquire(blocking=False):
            return "⏳ 任务执行中", "后台已有写库任务正在运行，请稍后再试。"
        try:
            wl = run_pre_market()
            res = run_auction_0925()
            return (
                "⚡ 已远程执行 09:25 竞价定盘",
                f"监控白名单 `{wl.get('watchlist', 0)}` 票，耗时 `{res.get('elapsed', 0):.2f}s`：✅ GO=`{res.get('go', 0)}` ｜ ❌ PASS=`{res.get('pass', 0)}`。",
            )
        finally:
            _JOB_EXEC_LOCK.release()

    if _is_catchup_command(q):
        if not _is_admin_sender(sender_open_id):
            return "🔒 无权限", "远程写库指令仅限管理员执行。"
        if not _JOB_EXEC_LOCK.acquire(blocking=False):
            return "⏳ 任务执行中", "后台已有写库任务正在运行，请稍后再试。"
        try:
            now_cu = datetime.now()
            hhmm_cu = now_cu.strftime("%H:%M")
            is_explicit_history = bool(re.search(r"昨天|昨日|前天|缺日|历史|补齐|补跑|/catchup", q))
            if now_cu.weekday() < 5 and hhmm_cu > "15:02" and not is_explicit_history:
                r1 = run_post_close()
                r2 = run_evening_enrich(r1["trade_date"])
                return (
                    "📦 已远程完成每日盘后增量更新",
                    f"交易日 `{r1['trade_date']}`｜情绪状态 `{r1['regime']}`｜潜龙作战卡 `{r1['candidates']}` 只｜轨三反转波段 `{r1.get('reversals', 0)}` 只｜龙虎榜 `{r2['lhb']}` 只｜晚间负面否决 `{r2['vetoed']}` 只。",
                )
            res = run_catchup_sync(lookback_days=10, refresh_index=True)
            inc = res.get("incomplete_bars") or []
            if inc:
                return (
                    "⚠️ 缺日补齐未通过完整度门禁（已拒绝写入残缺数据）",
                    f"最新已收盘交易日：`{res['latest_index_date']}`｜残缺拦截：`{', '.join(inc)}`｜已补齐涨停池 `{res['healed_pool_days']}` 天｜龙虎榜 `{res['healed_lhb_days']}` 天。\n"
                    f"请稍后网络恢复时再发 `补齐数据` 重试。",
                )
            extra_pc = ""
            latest_idx = str(res.get("latest_index_date") or "")
            latest_reg_df = ops.query_df("SELECT MAX(trade_date) AS d FROM regime_history")
            raw_reg = latest_reg_df["d"].iloc[0] if not latest_reg_df.empty else None
            latest_reg = "" if raw_reg is None or str(raw_reg).lower() == "nan" else str(raw_reg)
            needs_recalc = bool(
                res.get("healed_bars_rows", 0) > 0
                or res.get("healed_pool_days", 0) > 0
                or res.get("healed_lhb_days", 0) > 0
                or (latest_idx and latest_reg < latest_idx)
                or "盘后" in q
            )
            if latest_idx and needs_recalc:
                r1 = run_post_close(trade_date=latest_idx, skip_fetch=True)
                r2 = run_evening_enrich(r1["trade_date"])
                extra_pc = (
                    f"\n已同步重算 `{r1['trade_date']}` 盘后：情绪 `{r1['regime']}`｜作战卡 `{r1['candidates']}` 只｜"
                    f"轨三 `{r1.get('reversals', 0)}` 只｜龙虎榜 `{r2['lhb']}` 只。"
                )
                if now_cu.weekday() < 5 and hhmm_cu < "09:25":
                    try:
                        wl_res = run_pre_market(now_cu.strftime("%Y-%m-%d"))
                        extra_pc += f"\n已同步刷新今日 `{wl_res['trade_date']}` 09:25 竞价白名单（`{wl_res['watchlist']}` 只，基于 `{r1['trade_date']}` 最新作战卡）。"
                    except Exception as pm_exc:
                        log.warning("Post-catchup pre_market refresh skipped: %s", pm_exc)
            elif now_cu.weekday() < 5 and ("09:15" <= hhmm_cu <= "15:02"):
                extra_pc = "\n💡 *提示：当前处于盘中交易时段，历史缺日已齐全；实时盘口在每次提问时自动直连刷新，今日收盘日线将于 15:05 后入库。*"
            return (
                "🔄 本地数仓缺日检查与补齐完成",
                f"最新已收盘交易日：`{latest_idx}`｜补齐主板日线 `{res['healed_bars_rows']}` 行｜补齐涨停池 `{res['healed_pool_days']}` 天｜补齐龙虎榜 `{res['healed_lhb_days']}` 天。{extra_pc}",
            )
        finally:
            _JOB_EXEC_LOCK.release()

    if q in ("/crisis", "危机监控", "专项监控", "黑天鹅监控", "002015监控", "协鑫监控", "协鑫能科监控", "/002015"):
        from src.bot.crisis_monitor import build_crisis_status_report

        c_arg = "002015" if ("002015" in q or "协鑫" in q) else ""
        c_title, _, c_md = build_crisis_status_report(c_arg, ops=ops, include_news=True)
        return c_title, c_md

    m_crisis_code = re.match(r"^/crisis\s+([^\s]+)$", q, re.IGNORECASE)
    if m_crisis_code:
        from src.bot.crisis_monitor import build_crisis_status_report

        c_in, c_inv = resolve_stock_code_from_text(m_crisis_code.group(1))
        c_title, _, c_md = build_crisis_status_report(c_in if (c_in and not c_inv) else m_crisis_code.group(1), ops=ops, include_news=True)
        return c_title, c_md

    m_con = _CRISIS_ON_RE.match(q)
    if m_con:
        if not is_owner:
            return "🔒 无权限", "仅限本人可开启专项危机监控。"
        from src.bot.quant_tools import get_crisis_stock_monitor_context

        parts = m_con.group(1).strip().split()
        target_tok = parts[0]
        extra_peers = [p for p in parts[1:] if re.fullmatch(r"\d{6}", p)] or None
        return "🛡️ 专项危机盯盘已开启", get_crisis_stock_monitor_context(stock=target_tok, action="enable", peers=extra_peers)

    m_coff = _CRISIS_OFF_RE.match(q)
    if m_coff:
        if not is_owner:
            return "🔒 无权限", "仅限本人可关闭专项危机监控。"
        from src.bot.quant_tools import get_crisis_stock_monitor_context

        return "🛡️ 专项危机盯盘已关闭", get_crisis_stock_monitor_context(stock=m_coff.group(1).strip(), action="disable")

    if q in ("/ic_list", "/ic列表", "投委会报告", "投委会列表", "调研报告列表", "已调研股票", "看调研列表", "查研报列表", "有哪些研报"):
        from src.bot.quant_tools import get_ic_reports_summary_context

        return "📑 AI 投委会已归档调研报告清单", get_ic_reports_summary_context(ops=ops)

    m_ic_get = re.match(r"^(?:/ic_get|/ic\s*查|查研报|看研报)\s+([^\s]+)$", q, re.IGNORECASE)
    if m_ic_get:
        from src.bot.quant_tools import get_ic_saved_report_context

        raw_tok = m_ic_get.group(1).strip()
        c_g, c_inv = resolve_stock_code_from_text(raw_tok)
        ic_code = c_g if (c_g and not c_inv) else raw_tok
        return f"📄 AI 投委会历史研报 · {ic_code}", get_ic_saved_report_context(ic_code, ops=ops)

    m_ic_l1 = re.match(r"^/ic_l1\s+([0-9]{6})(?:\s+(SHORT|MID|LONG))?$", q, re.IGNORECASE)
    m_ic_l1_nat = None if m_ic_l1 else _IC_L1_NATURAL_RE.match(q)
    if m_ic_l1 or m_ic_l1_nat:
        from src.ic.debate_engine import run_l1_quick_screen

        h_map = {"SHORT": "SHORT_5D", "MID": "MID_20D", "LONG": "LONG_60D"}
        if m_ic_l1:
            ic_code = m_ic_l1.group(1)
            ic_h = h_map.get((m_ic_l1.group(2) or "MID").upper(), "MID_20D")
        else:
            tail_tok = m_ic_l1_nat.group(1).strip()  # type: ignore[union-attr]
            c_l1, c_inv = resolve_stock_code_from_text(tail_tok)
            if not c_l1 or c_inv:
                return "❓ 未识别股票标的", f"未能识别 `{tail_tok}`，请发送如 `快排雷 000063` 或 `快排雷 中兴通讯`。"
            ic_code = c_l1
            ic_h = "SHORT_5D" if "短线" in q else ("LONG_60D" if "长线" in q else "MID_20D")
        res = run_l1_quick_screen(ic_code, horizon=ic_h, ops=ops)
        md = (
            f"**L1 快速排雷结论：`{res['decision']}`** ｜ 数据体检 `{res['data_health']}` ｜ 风险等级 `{res.get('risk_level', '-')}`\n"
            f"- 标的：`{res['code']}` {res['name']}（现价 `{res['base_price']:.2f}`）\n"
            f"- 周总定性：{res.get('summary', '')}\n"
            + (f"- 下一步：已通过 L1 预审，可发 `/ic {res['code']}` 或 `深查 {res['code']}` 启动 L2 五人深度博弈。" if res.get("pass_to_l2") else "- 下一步：未通过 L1 排雷，暂不建议消耗 L2 算力或动手买入。")
        )
        return f"⚡ AI 投委会 L1 预审 · {res['code']} {res['name']}", md

    direct_ic_l2 = _parse_direct_ic_l2_request(q)
    if direct_ic_l2:
        from src.ic.debate_engine import format_ic_feishu_card, run_ic_debate

        ic_code, ic_h = direct_ic_l2
        with _IC_INFLIGHT_LOCK:
            if ic_code in _IC_INFLIGHT_CODES:
                return (
                    f"⏳ AI 投委会正在深度调研 · {ic_code}",
                    f"标的 **`{ic_code}`** 的 L2 五专家博弈任务已在后台运行中，请稍候原卡片自动刷新（预计 40–65 秒），勿重复触发。",
                )
            _IC_INFLIGHT_CODES.add(ic_code)
        try:
            res = run_ic_debate(ic_code, horizon=ic_h, mode=f"L2_{ic_h.split('_')[0]}", ops=ops)
            ic_title, _, ic_md = format_ic_feishu_card(res)
            return ic_title, ic_md
        finally:
            with _IC_INFLIGHT_LOCK:
                _IC_INFLIGHT_CODES.discard(ic_code)

    if _is_postclose_command(q):
        if not _is_admin_sender(sender_open_id):
            return "🔒 无权限", "远程写库指令仅限管理员执行。"
        now = datetime.now()
        if now.weekday() < 5 and "09:15" <= now.strftime("%H:%M") <= "15:02":
            return "⏸️ 盘中保护拦截", "当前处于交易时段（09:15–15:02），禁止盘中把盘口价当收盘价写入日线数仓，请 15:05 后再执行。"
        if not _JOB_EXEC_LOCK.acquire(blocking=False):
            return "⏳ 任务执行中", "后台已有写库任务正在运行，请稍后再试。"
        try:
            r1 = run_post_close()
            r2 = run_evening_enrich(r1["trade_date"])
            return (
                "📦 已远程完成每日盘后增量更新",
                f"交易日 `{r1['trade_date']}`｜情绪状态 `{r1['regime']}`｜潜龙作战卡 `{r1['candidates']}` 只｜轨三反转波段 `{r1.get('reversals', 0)}` 只｜龙虎榜 `{r2['lhb']}` 只｜晚间负面否决 `{r2['vetoed']}` 只。",
            )
        finally:
            _JOB_EXEC_LOCK.release()

    # Fast check for obviously invalid 6-digit stock code (skip money amounts like 100000/125000 & dates 202611)
    m_code = re.search(r"(?<![\d.])(\d{6})(?!\d|\s*(?:元|块|股|万|亿))", q)
    if m_code:
        raw6 = m_code.group(1)
        is_round_money = raw6.endswith("0000") and raw6[0] in "123456789"
        is_yyyymm = raw6.startswith(("202", "201")) and 1 <= int(raw6[4:6]) <= 12
        is_money_ctx = bool(re.search(r"本金|资金|资产|预算|怎么配|分配|仓位|总资产", q))
        if not is_round_money and not is_yyyymm and not is_money_ctx:
            code_chk, is_inv = resolve_stock_code_from_text(raw6)
            if is_inv and code_chk:
                return (
                    f"❓ 未查到股票代码 {code_chk}",
                    f"本地 A 股全市场标的库中未找到代码 **`{code_chk}`**（可能为退市股、指数代码或输错代码）。请核对 6 位 A 股代码或直接输入股票简称（如 `分析 利君股份`）。",
                )

    # --- Assemble Three-Tier Memory Context (owner-gated to prevent cross-group personal leaks!) ---
    session_summary, recent_history = get_working_memory_context(chat_id, keep_recent_msgs=8, ops=ops)
    mentioned_codes = re.findall(r"\b\d{6}\b", q)
    c_named, c_inv = resolve_stock_code_from_text(q)
    if c_named and not c_inv and c_named not in mentioned_codes:
        mentioned_codes.append(c_named)

    # --- Hard Account Permission Gate: 300/688/BSE buy queries rejected immediately (<50ms, zero wasted tool calls!) ---
    if (
        len(mentioned_codes) == 1
        and _BUY_DECISION_RE.search(q)
        and not re.search(r"风向标|对比|对照|板块热度|帮我看看走势", q)
    ):
        board_warn = get_non_mainboard_warning(mentioned_codes[0])
        if board_warn:
            c0 = mentioned_codes[0]
            intercept_md = (
                f"- **裁决**：**❌ 不能买（账户权限硬拦截）**\n"
                f"- **权限红线**：{board_warn}\n"
                f"- **纪律执行**：不制定买点与仓位计划，严禁越权交易。\n"
                f"- **下一步**：如需在**沪深主板（60/00）**找同题材可买替代票，直接回复 `帮我在主板找同题材可买替代票`。"
            )
            return f"🚫 账户权限硬拦截 · {c0}", intercept_md

    # --- Hard Behavioral Anti-Tilt Gates (<50ms, zero LLM negotiation: no averaging-down & daily sell-only lock!) ---
    if is_owner:
        anti_tilt_hit = _check_anti_tilt_hard_gates(q, mentioned_codes, ops=ops)
        if anti_tilt_hit is not None:
            return anti_tilt_hit

    # --- Anti-Naked-Answer Mandatory Pre-Fetch Guard (eliminates zero-tool hallucination on holdings/cash/buy turns!) ---
    prefetched_chunks: list[str] = []
    prefetched_tools: list[str] = []
    if is_owner:
        open_pos_hit_codes: list[str] = []
        recent_closed_hit_codes: list[str] = []
        open_pos_df = None
        today_closed_df = None
        today_ymd = datetime.now().strftime("%Y-%m-%d")
        since_7d = (datetime.now() - timedelta(days=7)).strftime("%Y-%m-%d")
        try:
            open_pos_df = ops.query_df(
                "SELECT code, name, shares, entry_price, entry_date, track, account_type FROM positions WHERE status = 'OPEN' ORDER BY pos_id ASC"
            )
            if open_pos_df is not None and not open_pos_df.empty:
                for _, pr in open_pos_df.iterrows():
                    pc = str(pr["code"] or "")
                    pn = str(pr["name"] or "")
                    if (pc and pc in q) or (pn and pn in q) or (pc in mentioned_codes):
                        open_pos_hit_codes.append(pc)
                        if pc not in mentioned_codes:
                            mentioned_codes.append(pc)
            recent_closed_df = ops.query_df(
                "SELECT code, name, shares, exit_date, exit_price, pnl_pct FROM positions WHERE status = 'CLOSED' AND exit_date >= ? ORDER BY pos_id DESC",
                (since_7d,),
            )
            if recent_closed_df is not None and not recent_closed_df.empty:
                today_closed_df = recent_closed_df[recent_closed_df["exit_date"].astype(str) == today_ymd]
                for _, cr in recent_closed_df.iterrows():
                    cc = str(cr["code"] or "")
                    cn = str(cr["name"] or "")
                    if (cc and cc in q) or (cn and cn in q) or (cc in mentioned_codes):
                        recent_closed_hit_codes.append(cc)
                        if cc not in mentioned_codes:
                            mentioned_codes.append(cc)
        except Exception:
            pass
        needs_pos_prefetch = (
            bool(open_pos_hit_codes)
            or bool(recent_closed_hit_codes)
            or bool(_PORTFOLIO_PREFETCH_RE.search(q))
        )
        needs_xray_prefetch = bool(
            (open_pos_hit_codes and _BUY_DECISION_RE.search(q))
            or (len(mentioned_codes) == 1 and _BUY_DECISION_RE.search(q))
        )
        pf_tasks: list[tuple[str, Any]] = []
        if needs_pos_prefetch:
            pf_tasks.append(("prefetched_positions", _TOOL_POOL.submit(get_positions_context)))
        if needs_xray_prefetch:
            target_c = open_pos_hit_codes[0] if open_pos_hit_codes else mentioned_codes[0]
            pf_tasks.append(("prefetched_stock_xray", _TOOL_POOL.submit(get_stock_xray_context, target_c)))
        for pf_name, pf_fut in pf_tasks:
            try:
                pf_res = pf_fut.result(timeout=15)
                if pf_res:
                    prefetched_tools.append(pf_name)
                    prefetched_chunks.append(pf_res)
            except Exception as exc:
                log.warning("Pre-fetch %s failed: %r", pf_name, exc)
        # Always inject a zero-latency SQLite ground-truth anchor of OPEN & today's CLOSED positions
        # even when full live prefetch wasn't triggered, so the LLM NEVER hallucinates that an OPEN stock was sold!
        has_open = open_pos_df is not None and not open_pos_df.empty
        has_today_closed = today_closed_df is not None and not today_closed_df.empty
        if not needs_pos_prefetch and (has_open or has_today_closed):
            def _fmt_open_anchor(r: Any) -> str:
                ed = str(r.get("entry_date") or "")[:10]
                t1_tag = "⚠️T+1今日不可卖" if ed == today_ymd else (f"建仓{ed}·今日可卖" if ed else "")
                suffix = f"/{t1_tag}" if t1_tag else ""
                return f"{r['code']}{r['name']}({int(r.get('shares') or 0)}股@{float(r.get('entry_price') or 0):.2f}/{r.get('track')}{suffix})"

            open_s = (
                "；".join(_fmt_open_anchor(r) for _, r in open_pos_df.iterrows())
                if has_open
                else "无"
            )
            closed_s = (
                "；".join(
                    f"{r['code']}{r['name']}({int(r.get('shares') or 0)}股@{float(r.get('exit_price') or 0):.2f})"
                    for _, r in today_closed_df.iterrows()
                )
                if has_today_closed
                else "无"
            )
            cash_anchor_line = ""
            try:
                from src.bot.live_guardian import compute_account_cash_summary

                ci_a = compute_account_cash_summary(ops)
                cash_anchor_line = (
                    f"\n- 账户资金锚点：总资产 `{ci_a['total_yuan']:.0f}` 元｜"
                    f"实盘短线已用 `{ci_a['short_yuan']:.0f}` 元｜"
                    f"可用现金 `{ci_a['avail_cash_yuan']:.0f}` 元｜"
                    f"短线剩余可新开预算 `{ci_a['remaining_short_budget_yuan']:.0f}` 元（严禁引用历史旧现金数！）"
                )
            except Exception:
                pass
            prefetched_chunks.append(
                f"【实盘持仓状态锚点（数据库唯一事实，严禁将助理历史建议当作用户已成交，亦严禁把今日新建仓当成可今日卖出的老仓）】\n"
                f"- 当前仍在持仓(OPEN)：{open_s}\n"
                f"- 今日已平仓(CLOSED)：{closed_s}{cash_anchor_line}"
            )

    memory_block = build_memory_prompt_block(user_query=q, mentioned_codes=mentioned_codes, ops=ops) if is_owner else ""
    clock_banner = get_market_clock_banner()

    # --- Run Native Function Calling Agent Loop ---
    clean_reply, used_model, called_tools, audit_log = call_agent_with_tools(
        user_query=q,
        clock_banner=clock_banner,
        memory_block=memory_block,
        session_summary=session_summary,
        recent_history=recent_history,
        max_tool_rounds=3,
        image_data_urls=image_data_urls,
        prefetched_context="\n\n".join(prefetched_chunks),
        prefetched_tools=prefetched_tools,
        prefetched_chunks=prefetched_chunks,
    )

    title = _choose_card_title(called_tools, q)
    if image_data_urls:
        if title == "🤖 AI 量化投研回复":
            title = "🖼️ 截图识别与盘口核验"
        elif not title.startswith("🖼️"):
            clean_t = re.sub(r"^[^\u4e00-\u9fffA-Za-z0-9]+\s*", "", title).strip()
            title = f"🖼️ 截图核验 · {clean_t}" if clean_t else "🖼️ 截图识别与盘口核验"
    unique_tools = [t for t in dict.fromkeys(called_tools) if t != "bear_red_team_critic"]
    critic_badge = " ｜ 🛡️ 红蓝军空头已质询" if "bear_red_team_critic" in called_tools else ""
    img_badge = f" ｜ 🖼️ 已解析 `{len(image_data_urls)}` 张截图" if image_data_urls else ""
    tools_badge = f" ｜ 🛠️ 工具：`{', '.join(unique_tools)}`" if unique_tools else ""
    display_reply = f"{clean_reply}\n\n---\n*🤖 模型：`{used_model}`{critic_badge}{img_badge}{tools_badge}*"

    # Persist clean assistant content (without footer!) so LLM never duplicates footers on multi-turn!
    if persist_history and chat_id:
        ops.append_chat_turn(chat_id, "user", q, tool_context=audit_log, model=used_model)
        ops.append_chat_turn(chat_id, "assistant", clean_reply, tool_context="", model=used_model)
        if run_bg_memory and is_owner:
            turn_codes = list(dict.fromkeys(mentioned_codes + re.findall(r"\b[036]\d{5}\b", audit_log)))[:15]
            schedule_background_memory_tasks(chat_id, q, clean_reply, model=used_model, tool_codes=turn_codes)

    return title, display_reply


def _acquire_single_instance_lock() -> object | None:
    """Prevent duplicate Feishu WebSocket bots from colliding on the same machine."""
    lock_path = get_warehouse_dir() / ".feishu_bot.lock"
    f = open(lock_path, "w", encoding="utf-8")
    try:
        if os.name == "nt":
            import msvcrt

            msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl

            fcntl.flock(f.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        f.write(f"{os.getpid()}\n")
        f.flush()
        return f
    except OSError:
        f.close()
        return None


class FeishuAIBotRunner:
    def __init__(self, app_id: str, app_secret: str):
        self.app_id = app_id
        self.app_secret = app_secret
        self.api_client = (
            lark.Client.builder()
            .app_id(app_id)
            .app_secret(app_secret)
            .log_level(lark.LogLevel.INFO)
            .build()
        )

    def _reply_card(self, message_id: str, title: str, markdown_body: str, header_color: str = "blue") -> str | None:
        """Reply with Feishu Card JSON 2.0 (auto-fallback to Card 1.0) and return reply message_id."""
        card = build_feishu_card_v2(title, markdown_body, header_color=header_color)
        req = (
            ReplyMessageRequest.builder()
            .message_id(message_id)
            .request_body(
                ReplyMessageRequestBody.builder()
                .msg_type("interactive")
                .content(json.dumps(card, ensure_ascii=False))
                .build()
            )
            .build()
        )
        resp = self.api_client.im.v1.message.reply(req)
        if resp.success():
            return getattr(getattr(resp, "data", None), "message_id", None)

        log.warning("Card v2 reply failed (code=%s msg=%s), falling back to Card v1", resp.code, resp.msg)
        fallback_md = re.sub(r"^#{1,6}\s+(.+)$", r"**\1**", markdown_body, flags=re.MULTILINE)
        card_v1 = {
            "config": {"wide_screen_mode": True},
            "header": {"title": {"tag": "plain_text", "content": title}, "template": header_color},
            "elements": [{"tag": "markdown", "content": fallback_md[:3800]}],
        }
        req_v1 = (
            ReplyMessageRequest.builder()
            .message_id(message_id)
            .request_body(
                ReplyMessageRequestBody.builder()
                .msg_type("interactive")
                .content(json.dumps(card_v1, ensure_ascii=False))
                .build()
            )
            .build()
        )
        resp2 = self.api_client.im.v1.message.reply(req_v1)
        if not resp2.success():
            log.error("Failed to reply Feishu message (v1 fallback): code=%s msg=%s", resp2.code, resp2.msg)
            return None
        return getattr(getattr(resp2, "data", None), "message_id", None)

    def _patch_card(self, reply_msg_id: str, title: str, markdown_body: str, header_color: str = "blue") -> bool:
        """Update an existing placeholder Feishu card in-place via PATCH."""
        card = build_feishu_card_v2(title, markdown_body, header_color=header_color)
        req = (
            PatchMessageRequest.builder()
            .message_id(reply_msg_id)
            .request_body(
                PatchMessageRequestBody.builder()
                .content(json.dumps(card, ensure_ascii=False))
                .build()
            )
            .build()
        )
        resp = self.api_client.im.v1.message.patch(req)
        if not resp.success():
            log.warning("Patch card failed (code=%s msg=%s)", resp.code, resp.msg)
            return False
        return True

    def _is_instant_local_command(self, text: str) -> bool:
        q = re.sub(r"@_user_\d+", "", text).strip()
        if not q or q in (
            "/clear", "清空记忆", "重置对话", "清空全部记忆", "/clear_all",
            "查看记忆", "我的记忆", "/memory", "记忆", "帮助", "help", "菜单", "你能做什么",
            "AI战绩", "预测战绩", "预测校准", "/predictions",
            "持仓简报", "持仓操作", "我的持仓操作", "/holdings",
            "整理记忆", "清洗记忆", "/consolidate",
            "/ic_list", "/ic列表", "投委会报告", "投委会列表", "调研报告列表", "已调研股票",
            "看调研列表", "查研报列表", "有哪些研报",
        ):
            return True
        if re.match(r"^(?:/ic_get|/ic\s*查|查研报|看研报)\s+[^\s]+$", q, re.IGNORECASE):
            return True
        if _CRISIS_ON_RE.match(q) or _CRISIS_OFF_RE.match(q):
            return True
        if _FAST_AUCTION_RE.match(q):
            return True
        return bool(re.match(r"^(请)?(帮我)?(记住|忘掉|忘记|删除记忆)[：:\s#]+", q))

    def _download_image_data_url(self, message_id: str, image_key: str) -> str | None:
        """Download a Feishu message image resource and convert to base64 data URI (<= 4MB)."""
        if not message_id or not image_key:
            return None
        try:
            req = (
                GetMessageResourceRequest.builder()
                .message_id(message_id)
                .file_key(image_key)
                .type("image")
                .build()
            )
            resp = self.api_client.im.v1.message_resource.get(req)
            if not resp.success():
                log.warning(
                    "Download Feishu image failed (msg=%s key=%s): code=%s msg=%s",
                    message_id,
                    image_key,
                    resp.code,
                    resp.msg,
                )
                return None
            file_obj = getattr(resp, "file", None)
            raw = file_obj.read() if file_obj and hasattr(file_obj, "read") else b""
            if not raw or len(raw) > 4 * 1024 * 1024:
                log.warning("Feishu image empty or too large (%d bytes) for %s", len(raw), image_key)
                return None
            mime = "image/png"
            if raw[:3] == b"\xff\xd8\xff":
                mime = "image/jpeg"
            elif raw[:4] == b"RIFF" and raw[8:12] == b"WEBP":
                mime = "image/webp"
            elif raw[:4] == b"GIF8":
                mime = "image/gif"
            b64 = base64.b64encode(raw).decode("ascii")
            return f"data:{mime};base64,{b64}"
        except Exception as exc:
            log.warning("Exception downloading Feishu image %s: %s", image_key, exc)
            return None

    @staticmethod
    def _prune_recent_images_locked(now_ts: float) -> None:
        """Remove expired (>180s) cached images and enforce max key cap (must hold _SEEN_LOCK)."""
        stale_keys: list[tuple[str, str]] = []
        for k, dq in _RECENT_CHAT_IMAGES.items():
            while dq and (now_ts - dq[0][2]) > _RECENT_IMG_TTL_SEC:
                dq.popleft()
            if not dq:
                stale_keys.append(k)
        for k in stale_keys:
            _RECENT_CHAT_IMAGES.pop(k, None)
        if len(_RECENT_CHAT_IMAGES) > _RECENT_IMG_MAX_KEYS:
            # Evict oldest keys by most recent image timestamp
            ordered = sorted(_RECENT_CHAT_IMAGES.items(), key=lambda kv: kv[1][-1][2])
            for k, _ in ordered[: len(_RECENT_CHAT_IMAGES) - _RECENT_IMG_MAX_KEYS]:
                _RECENT_CHAT_IMAGES.pop(k, None)

    @classmethod
    def _cache_recent_image(cls, chat_id: str, sender_open_id: str | None, msg_id: str, img_key: str) -> None:
        now_ts = time.time()
        key = (chat_id, sender_open_id or "")
        with _SEEN_LOCK:
            cls._prune_recent_images_locked(now_ts)
            dq = _RECENT_CHAT_IMAGES.setdefault(key, deque(maxlen=2))
            dq.append((msg_id, img_key, now_ts))

    @classmethod
    def _pop_recent_images(cls, chat_id: str, sender_open_id: str | None) -> list[tuple[str, str]]:
        """Pop fresh (<=180s) images for the same sender in this chat (falls back to same chat if sender missing)."""
        now_ts = time.time()
        key = (chat_id, sender_open_id or "")
        with _SEEN_LOCK:
            cls._prune_recent_images_locked(now_ts)
            dq = _RECENT_CHAT_IMAGES.pop(key, None)
            if not dq and not sender_open_id:
                for k in list(_RECENT_CHAT_IMAGES.keys()):
                    if k[0] == chat_id:
                        dq = _RECENT_CHAT_IMAGES.pop(k, None)
                        break
            if not dq:
                return []
            return [(m_id, ik) for m_id, ik, ts in dq if (now_ts - ts) <= _RECENT_IMG_TTL_SEC]

    @staticmethod
    def _extract_post_text_and_images(content_obj: Any) -> tuple[str, list[str]]:
        """Extract plain text and all image_key entries from Feishu rich-text (`post`) message content."""
        if not isinstance(content_obj, dict):
            return "", []
        texts: list[str] = []
        img_keys: list[str] = []
        title = str(content_obj.get("title") or "").strip()
        if title:
            texts.append(title)
        body = content_obj.get("content")
        if not isinstance(body, list):
            # Some Feishu payloads nest under zh_cn / en_us; only stop when a valid content list is found
            for loc in ("zh_cn", "en_us"):
                sub = content_obj.get(loc)
                if isinstance(sub, dict) and isinstance(sub.get("content"), list):
                    st = str(sub.get("title") or "").strip()
                    if st:
                        texts.append(st)
                    body = sub.get("content")
                    break
        if isinstance(body, list):
            for para in body:
                if not isinstance(para, list):
                    continue
                line_parts: list[str] = []
                for el in para:
                    if not isinstance(el, dict):
                        continue
                    tag = str(el.get("tag") or "")
                    if tag in ("text", "a"):
                        t = str(el.get("text") or "")
                        if t:
                            line_parts.append(t)
                    elif tag == "img":
                        ik = str(el.get("image_key") or "").strip()
                        if ik:
                            img_keys.append(ik)
                line_str = "".join(line_parts).strip()
                if line_str:
                    texts.append(line_str)
        return "\n".join(texts).strip(), img_keys

    def _handle_async(
        self,
        message_id: str,
        text: str,
        sender_open_id: str | None,
        chat_id: str | None,
        image_refs: list[tuple[str, str]] | None = None,
    ) -> None:
        placeholder_id: str | None = None
        try:
            # Instant 200ms placeholder card so users never feel a silent freeze!
            # Special async-style placeholder for L2 IC debate (~45-60s) so it never blocks or times out in 18s tool pool.
            ic_l2_req = _parse_direct_ic_l2_request(text)
            if ic_l2_req:
                ic_c, ic_h = ic_l2_req
                placeholder_id = self._reply_card(
                    message_id,
                    f"⏳ AI 投委会 L2 五专家正在深度博弈 · {ic_c}",
                    f"已启动五位固定专家（老陈/阿K/林博士/周总/苏总监）针对 **`{ic_c}`**（周期 `{ic_h}`）的两轮多空对抗与 Stage 0 全源体检，预计 **40–65 秒** 内原地刷新终审裁决与独立 HTML 研报路径...",
                    header_color="wathet",
                )
            elif image_refs or not self._is_instant_local_command(text):
                ph_title = "🖼️ 正在识别截图并核验实时行情..." if image_refs else "⏳ 正在调取数仓与实时行情..."
                ph_body = (
                    "AI 投研助理正在下载并识别你的截图，同时并行调取本地数仓与实时盘口交叉核验，预计 **5–18 秒** 内原地刷新..."
                    if image_refs
                    else "AI 投研助理正在并行查询本地量化数仓、实时盘口与筹码数据，预计 **5–15 秒** 内原地刷新研判结果..."
                )
                placeholder_id = self._reply_card(message_id, ph_title, ph_body, header_color="wathet")

            image_data_urls: list[str] = []
            for ref_msg_id, img_key in (image_refs or [])[:2]:
                url = self._download_image_data_url(ref_msg_id, img_key)
                if url:
                    image_data_urls.append(url)
            if image_refs and not image_data_urls:
                text = (text + "\n（系统注：尝试下载用户飞书截图失败，请礼貌说明并提醒检查应用 im:resource 权限，同时尽力用本地工具回复文字部分。）").strip()

            title, reply_md = route_and_answer(
                text,
                sender_open_id=sender_open_id,
                chat_id=chat_id,
                persist_history=True,
                image_data_urls=image_data_urls or None,
            )
            if placeholder_id:
                if not self._patch_card(placeholder_id, title, reply_md, header_color="blue"):
                    self._reply_card(message_id, title, reply_md, header_color="blue")
            else:
                self._reply_card(message_id, title, reply_md, header_color="blue")
        except Exception:
            log.exception("Error processing message %s", message_id)
            err_md = "本地处理时遇到临时错误，详细日志已记录到服务端，请稍后重试。"
            if placeholder_id:
                self._patch_card(placeholder_id, "⚠️ 处理异常", err_md, header_color="red")
            else:
                self._reply_card(message_id, "⚠️ 处理异常", err_md, header_color="red")

    def on_message(self, data: P2ImMessageReceiveV1) -> None:
        try:
            msg = data.event.message
            msg_id = msg.message_id
            chat_id = getattr(msg, "chat_id", None)
            chat_type = getattr(msg, "chat_type", "")
            with _SEEN_LOCK:
                if msg_id in _SEEN_MSG_IDS:
                    return
                _SEEN_MSG_IDS.append(msg_id)

            mtype = str(getattr(msg, "message_type", "") or "")
            if mtype not in ("text", "image", "post"):
                return

            sender_open_id = None
            try:
                sender_open_id = data.event.sender.sender_id.open_id
            except Exception:
                pass

            try:
                parsed_obj = json.loads(msg.content or "{}")
                content_obj = parsed_obj if isinstance(parsed_obj, dict) else {}
            except Exception:
                content_obj = {}

            # Cache plain image messages sent in group chat (which cannot carry @mentions) for 180s per sender!
            if mtype == "image":
                img_key = str(content_obj.get("image_key") or "").strip()
                if not img_key:
                    return
                if chat_type == "group" and not getattr(msg, "mentions", None):
                    if chat_id:
                        self._cache_recent_image(chat_id, sender_open_id, msg_id, img_key)
                    log.info("Cached recent group image (%s, chat=%s, key=%s) for 180s follow-up", msg_id, chat_id, img_key)
                    return
                text = "请识别这张股票行情/盘口/资金截图中的核心数据，并结合本地数仓与实时行情交叉核验后给出研判。"
                log.info("Received Feishu image message (%s, chat=%s, key=%s)", msg_id, chat_id, img_key)
                _WORKER_POOL.submit(self._handle_async, msg_id, text, sender_open_id, chat_id, [(msg_id, img_key)])
                return

            if chat_type == "group" and not getattr(msg, "mentions", None):
                return

            image_refs: list[tuple[str, str]] = []
            if mtype == "post":
                text, post_imgs = self._extract_post_text_and_images(content_obj)
                image_refs = [(msg_id, ik) for ik in post_imgs[:2]]
                if not text and image_refs:
                    text = "请识别这张图文消息里的截图并结合实时行情给出研判。"
            else:
                text = str(content_obj.get("text") or "").strip()

            # If message has no embedded image yet explicitly refers to a screenshot just sent by same sender, auto-attach & consume!
            if not image_refs and chat_id and text and _IMAGE_REF_RE.search(text):
                popped = self._pop_recent_images(chat_id, sender_open_id)
                if popped:
                    image_refs.extend(popped[:2])
                    log.info("Auto-attached %d recent group image(s) for follow-up %s", len(image_refs), msg_id)

            if not text and not image_refs:
                return
            log.info("Received Feishu %s message (%s, chat=%s, imgs=%d): %s", mtype, msg_id, chat_id, len(image_refs), text[:80])
            _WORKER_POOL.submit(self._handle_async, msg_id, text, sender_open_id, chat_id, image_refs or None)
        except Exception:
            log.exception("Unhandled error in Feishu on_message callback")

    def start(self) -> None:
        handler = (
            lark.EventDispatcherHandler.builder("", "")
            .register_p2_im_message_receive_v1(self.on_message)
            .build()
        )
        ws_client = lark.ws.Client(
            self.app_id,
            self.app_secret,
            event_handler=handler,
            log_level=lark.LogLevel.INFO,
        )
        log.info("Starting Feishu Long-Connection AI Quant Bot (app_id=%s...)...", self.app_id[:8])
        ws_client.start()


def main() -> None:
    for k in ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "http_proxy", "https_proxy", "all_proxy"):
        os.environ.pop(k, None)
    app_id = (os.getenv("FEISHU_APP_ID") or "").strip()
    app_secret = (os.getenv("FEISHU_APP_SECRET") or "").strip()
    if not app_id or not app_secret:
        raise SystemExit("请先在 d:\\repos\\makemerich\\.env 中填入 FEISHU_APP_ID 和 FEISHU_APP_SECRET！")

    lock_handle = _acquire_single_instance_lock()
    if lock_handle is None:
        log.warning("Another makemerich Feishu AI Bot instance is already running; exiting cleanly.")
        return

    # Start intraday watchdog (09:30-10:35 & 14:40-14:56) and boot-time data catch-up check
    start_intraday_guardian()
    maybe_auto_catchup_on_startup()

    backoff = 5
    while True:
        try:
            runner = FeishuAIBotRunner(app_id, app_secret)
            runner.start()
            backoff = 5
        except KeyboardInterrupt:
            break
        except Exception as exc:
            log.warning("Feishu WS disconnected (%s), reconnecting in %ds...", exc, backoff)
            time.sleep(backoff)
            backoff = min(backoff * 2, 60)


if __name__ == "__main__":
    main()
