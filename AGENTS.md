# makemerich Workspace Rules

## 启动规范

当用户在当前项目说“启动”时，必须同时启动或确认以下两个核心服务均处于健康运行状态（缺哪个就补起哪个，已健康运行的保留勿重复多开）：

1. **Streamlit 作战工作台**：
   - 解释器：`C:\Users\ASUS\AppData\Local\Programs\Python\Python311\python.exe`（禁止使用 WindowsApps 假存根）
   - 启动命令：`python -m streamlit run app/main.py --server.port 8501 --server.headless true --browser.gatherUsageStats false`
   - 验收：`http://127.0.0.1:8501/_stcore/health` 返回 `ok`

2. **飞书长连接 AI 量化机器人**：
   - 解释器：`C:\Users\ASUS\AppData\Local\Programs\Python\Python311\python.exe`
   - 启动前清空代理环境变量：`HTTP_PROXY`、`HTTPS_PROXY`、`ALL_PROXY`
   - 启动命令：`python -m src.bot.feishu_ai_bot`（也可参考 `scripts/start_feishu_bot.ps1`）
   - 验收：进程存活、当日日志 `warehouse/logs/makemerich_bot_YYYY-MM-DD.log` 已输出 `Starting Feishu Long-Connection AI Quant Bot` 且存在已建立的 443 长连接
