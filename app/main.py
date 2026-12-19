from __future__ import annotations

import hmac
import os
from pathlib import Path
import sys

from dotenv import load_dotenv
import streamlit as st

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.infra.storage import OpsDB

load_dotenv()

st.set_page_config(page_title="makemerich v2 — 妖股底层逻辑作战系统", layout="wide")

MODEL_OPTIONS = {
    "deepseek-v4-1-flash-261017": "DeepSeek-V4.1-Flash 标准版（极速实时）",
    "deepseek-v4-1-flash-economy-261017": "DeepSeek-V4.1-Flash 经济版（同权重省钱）",
}


@st.cache_resource
def _login_guard() -> dict:
    return {"fails": 0, "locked_until": 0.0}


def _require_password_if_configured() -> None:
    """When deployed to a public domain, set MAKEMERICH_APP_PASSWORD in .env to lock access."""
    import time

    expected = (os.getenv("MAKEMERICH_APP_PASSWORD") or "").strip()
    if not expected:
        return
    if expected == "change_me_strong_password":
        st.error("🚨 安全拦截：检测到 `.env` 仍在使用默认弱密码 `change_me_strong_password`，请修改为强密码后再访问！")
        st.stop()
    if st.session_state.get("_authed"):
        return

    guard = _login_guard()
    now = time.time()
    if now < guard["locked_until"]:
        rem = int(guard["locked_until"] - now)
        st.error(f"🔒 登录错误次数过多，已锁定 {rem} 秒，请稍后再试。")
        st.stop()

    st.title("🔐 makemerich v2 — 登录验证")
    with st.form("login_form"):
        pwd = st.text_input("请输入访问密码", type="password")
        if st.form_submit_button("进入作战工作台"):
            if hmac.compare_digest(pwd, expected):
                guard["fails"] = 0
                st.session_state["_authed"] = True
                st.rerun()
            else:
                guard["fails"] += 1
                if guard["fails"] >= 5:
                    guard["locked_until"] = time.time() + 300
                    guard["fails"] = 0
                    st.error("连续 5 次密码错误，已锁定 5 分钟。")
                else:
                    st.error(f"密码错误（剩余 {5 - guard['fails']} 次机会）")
    st.stop()


def _render_sidebar_model_switcher() -> None:
    ops = OpsDB()
    env_default = (os.getenv("LLM_MODEL") or "deepseek-v4-1-flash-261017").strip()
    if env_default not in MODEL_OPTIONS:
        env_default = "deepseek-v4-1-flash-261017"
    current = ops.get_setting("llm_model", env_default)
    if current not in MODEL_OPTIONS:
        current = "deepseek-v4-1-flash-261017"

    keys = list(MODEL_OPTIONS.keys())
    with st.sidebar:
        st.divider()
        st.markdown("#### 🤖 飞书 AI 机器人模型")
        chosen = st.selectbox(
            "切换火山方舟推理模型（热生效，无需重启机器人）",
            options=keys,
            index=keys.index(current),
            format_func=lambda k: MODEL_OPTIONS[k],
            key="sidebar_llm_model_select",
        )
        if chosen != current:
            ops.set_setting("llm_model", chosen)
            st.success(f"已切换为 `{chosen}`")
        st.caption(f"当前生效：`{chosen}`")
        try:
            from src.jobs.catchup_sync import check_data_freshness

            ok, warn = check_data_freshness(ops=ops)
            if not ok and warn:
                st.error(warn)
            else:
                st.caption("🟢 本地主板数仓已同步至最新收盘日")
        except Exception:
            pass


_require_password_if_configured()
_render_sidebar_model_switcher()

pages = [
    st.Page("pages/3_持仓与退出纪律.py", title="持仓与复盘看板", icon="🛡️", default=True),
    st.Page("pages/6_AI投委会深度研判.py", title="AI 投委会研报与进化", icon="⚖️"),
    st.Page("pages/4_七年回测与复盘.py", title="7年回测与准入审计", icon="📊"),
    st.Page("pages/1_今日作战卡.py", title="今日作战卡 (盘后)", icon="🎯"),
    st.Page("pages/2_竞价确认台_0925.py", title="09:25 竞价确认台", icon="⚡"),
    st.Page("pages/5_AI记忆与自选运维.py", title="AI记忆·自选·运维台", icon="🧠"),
]

nav = st.navigation(pages)
nav.run()
