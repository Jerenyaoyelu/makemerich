# makemerich v2 — A 股妖股底层逻辑识别与双轨作战系统

基于 2019–2026 全市场实证与三方独立红队会审（量化审计 / 系统架构 / A 股实战微结构）从零重构的个人级 A 股量化研究与作战平台。旧版原型已完整归档至 `legacy/`。

## 核心架构与红队防线

1. **不可变点时数仓（Parquet + DuckDB ASOF JOIN + SQLite WAL）**
   - `daily_bars`：双口径 `fqt=0`（不复权低价锚与精确涨跌停价）+ `adj_factor`（精确复权收益与均线）+ 历史反推自由流通市值（消除未来股本前视）。
   - `holders_pit`：2019–2026 多期十大流通股东，按真实公告披露日 `NOTICE_DATE`（缺省按法定最晚披露日）严格对齐 `ASOF JOIN (trade_date >= effective_date)`，4 类拆分（产业锁定 / 公募外资机构阻力 / 私募 / 牛散）。
   - `index_bars`：法定异动基准指数（上证 `000001.SH`、深证A指 `399107.SZ`、创业板综 `399102.SZ`、科创50 `000688.SH`）。
   - 全链路强制 `requests.Session.trust_env = False`，彻底免疫 Windows 系统代理 `ProxyError`。
2. **四大核心引擎**
   - **`MarketRegimeEngine`（4 态情绪熔断路由器）**：S0 退潮熔断（轨一锁死 0%）/ S1 冰点切换 / S2 连板主升 / S3 放量容量趋势 + 个人策略连续亏损冷却锁。
   - **`RegPressureEngine`（监管严重异动引擎）**：精确测算 10 日 +100% / 30 日 +200% 剩余安全板数 `boards_left`（`<=1` 红灯禁买）。
   - **`ThemeClusterEngine` + 公告排雷**：同花顺 `reason` 跨行业原子聚类 + 4 级角色标定（`TAIL_FOLLOWER` 禁买）+ 东财负面公告（减持/澄清/问询/异动）一票否决。
   - **纯点时 `Capital Score`**：剔除 `cap=0` 脏数据与非一字 `turn_expand` 假因子，内置豆包“封单比 ≥ 5% 可买子集”逆向选择避坑红牌。
3. **7 年路径依赖回测与统计准入门槛**
   - 严格 T+1 可执行买入价（`T+1 Open` / `T+1 Limit Buy`）+ 一字涨停禁买 + **一字跌停卖不出顺延** + 双边 0.8% 滑点与历史印花税分段 + 2,000 次 Bootstrap 95% CI 与 Top-2 / 最佳单月压力测试。

## 快速使用

```bash
# 1. 安装依赖
pip install -r requirements.txt

# 2. 冷启动回填点时数仓（指数 + 31期PIT股东 + 主板7年双口径日线 + 近期涨停池）
python -m src.jobs.backfill_warehouse --ths-days 20

# 3. 运行 7 年路径依赖回测与 Bootstrap 统计准入大考
python -m src.jobs.run_backtest_audit

# 4. 每日 4 段自动化调度（可接入 Windows Task Scheduler）
python -m src.jobs.job_post_close       # 15:35 盘后快扫 + 输出 <=3 只作战卡
python -m src.jobs.job_evening_enrich   # 18:15 龙虎榜 + 晚间负面公告一票否决
python -m src.jobs.job_pre_market       # 08:45 深夜公告补漏 + 冻结 <=80 只竞价白名单
python -m src.jobs.job_auction_0925     # 09:25:10 <2秒极速竞价 GO/PASS 定盘

# 5. 启动极薄只读 4 页作战工作台（秒开，零同步爬虫）
streamlit run app/main.py

# 6. 运行全套单元测试
pytest -v
```
