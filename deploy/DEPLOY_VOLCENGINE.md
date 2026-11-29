# 火山引擎云服务器 + 域名 + 飞书机器人 5 分钟上线指南

本套部署采用 **Docker Compose 三容器架构**：
- `makemerich-web`：极薄只读 4 页 Streamlit 工作台（带登录密码门禁）
- `makemerich-scheduler`：内置 `Asia/Shanghai` 定时任务，工作日自动执行 `08:45 / 09:25:15 / 15:35 / 18:15` 与周日 `20:00` 增量维护，自动推送飞书交互卡片
- `makemerich-caddy`：自动申请并续期免费 Let's Encrypt HTTPS 证书，直接绑定你的域名

---

## 第一步：在火山引擎控制台做好 2 项准备

1. **安全组放行端口**：在火山引擎 ECS 安全组入方向放行 TCP `80`、`443`（`8501` 仅绑定宿主机 `127.0.0.1`，无需对外暴露，更安全）。
2. **域名 DNS 解析**：将你的域名（如 `stock.yourdomain.com`）添加一条 `A` 记录指向火山引擎服务器的公网 IP。*(注：若走国内机房 80/443，确保域名已完成 ICP 备案；如未备案可改用非 80/443 端口如 `8443` 或直接用 IP:8501)*。

## 第二步：在飞书群创建自定义机器人（1 分钟）

1. 在飞书建一个只有你自己的私人通知群（或量化群）→ 右上角 `设置` → `群机器人` → `添加机器人` → `自定义机器人`。
2. 复制生成的 **Webhook 地址**（`https://open.feishu.cn/open-apis/bot/v2/hook/...`）；建议勾选「签名校验」并复制 **密钥（Secret）**。

## 第三步：从家里电脑打包上传代码与 247 MB 现成数仓（无需在服务器重爬 7 年！）

在家里电脑 PowerShell 执行（替换 `root@你的火山IP`）：

```powershell
cd d:\repos\makemerich
# 1. 把本地 247MB 完整 7 年点时数仓打包（压缩后约 190MB）
tar -czf warehouse_seed.tar.gz warehouse

# 2. 在服务器创建目录并上传代码 + 数仓
ssh root@你的火山IP "mkdir -p /opt/makemerich"
scp -r app config deploy src scripts requirements.txt Dockerfile docker-compose.yml .env.example root@你的火山IP:/opt/makemerich/
scp warehouse_seed.tar.gz root@你的火山IP:/opt/makemerich/
```

## 第四步：在火山引擎服务器启动上线

SSH 登录火山引擎服务器执行：

```bash
cd /opt/makemerich
tar -xzf warehouse_seed.tar.gz && rm -f warehouse_seed.tar.gz

# 配置环境变量（填入飞书 Webhook、访问密码与你的域名）
cp .env.example .env
nano .env

# 启动全部 3 个容器（首次构建约 1-2 分钟）
docker compose up -d --build

# 查看容器状态
docker compose ps
```

## 第五步：立刻测试飞书推送是否打通！

```bash
# 手动触发一次盘后飞书卡片推送测试（手机飞书 2 秒内应收到卡片）
docker exec makemerich-scheduler python -m src.jobs.job_evening_enrich --date 2026-11-27

# 手动测试一次 09:25 竞价定盘飞书卡片推送
docker exec makemerich-scheduler python -m src.jobs.job_auction_0925 --date 2026-11-30
```

手机飞书收到卡片、浏览器打开 `https://你的域名` 输入密码进入工作台，即宣告全自动线上部署成功！
