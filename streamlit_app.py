import streamlit as st
import html
import asyncio
import uuid
import sqlite3
from pathlib import Path
from datetime import datetime
import json
import base64
from RAG_chatbot import sync_rag_interface, initialize_rag

# ============================
# SESSION-LEVEL CACHING
# ============================
if "db_conn" not in st.session_state:
    def init_db():
        conn = sqlite3.connect("chat_history.db", check_same_thread=False)
        cursor = conn.cursor()

        # ── existing chat_history & conversation_state tables ───────────────
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS chat_history (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                username TEXT NOT NULL,
                session_id TEXT NOT NULL,
                role TEXT NOT NULL,
                content TEXT NOT NULL,
                timestamp DATETIME DEFAULT CURRENT_TIMESTAMP
            )""")
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS conversation_state (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                username TEXT NOT NULL,
                session_id TEXT NOT NULL,
                state TEXT NOT NULL,
                timestamp DATETIME DEFAULT CURRENT_TIMESTAMP
            )""")
        # add chat_name column if missing
        cursor.execute("PRAGMA table_info(conversation_state)")
        if 'chat_name' not in [col[1] for col in cursor.fetchall()]:
            cursor.execute("ALTER TABLE conversation_state ADD COLUMN chat_name TEXT")

        # ── NEW users table ───────────────────────────────────────────────────
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS users (
                username TEXT PRIMARY KEY,
                password TEXT NOT NULL
            )""")

        conn.commit()
        return conn

    st.session_state.db_conn = init_db()

# ============================
# INITIAL SESSION STATE
# ============================
for key in ["authenticated", "username", "session_id", "chat_metadata", "rag_initialized"]:
    if key not in st.session_state:
        if key == "session_id":
            st.session_state.session_id = str(uuid.uuid4())
        elif key == "authenticated":
            st.session_state.authenticated = False
        elif key == "chat_metadata":
            st.session_state.chat_metadata = {}
        elif key == "rag_initialized":
            st.session_state.rag_initialized = False
        else:
            st.session_state[key] = None
if "messages" not in st.session_state:
    st.session_state.messages = []
if "educational_material" not in st.session_state:
    st.session_state.educational_material = []

# ============================
# DATABASE HELPER FUNCTIONS
# ============================
def get_chat_history(username: str, session_id: str):
    cursor = st.session_state.db_conn.cursor()
    cursor.execute(
        """
        SELECT role, content
        FROM chat_history
        WHERE username = ? AND session_id = ?
        ORDER BY id
        """, (username, session_id)
    )
    return [{"role": role, "content": content} for role, content in cursor.fetchall()]

def save_message(username: str, session_id: str, role: str, content: str):
    cursor = st.session_state.db_conn.cursor()
    cursor.execute(
        "INSERT INTO chat_history (username, session_id, role, content) VALUES (?, ?, ?, ?)",
        (username, session_id, role, content)
    )
    st.session_state.db_conn.commit()

class MemorySaver:
    def __init__(self, db_conn):
        self.conn = db_conn

    def save_state(self, username: str, session_id: str, state: dict):
        cursor = self.conn.cursor()
        cursor.execute(
            "INSERT INTO conversation_state (username, session_id, state) VALUES (?, ?, ?)",
            (username, session_id, json.dumps(state))
        )
        self.conn.commit()

    def save_metadata(self, username: str, session_id: str, chat_name: str, state: dict = None):
        cursor = self.conn.cursor()
        cursor.execute(
            "SELECT id FROM conversation_state WHERE username = ? AND session_id = ?",
            (username, session_id)
        )
        result = cursor.fetchone()
        state_json = json.dumps(state) if state else "{}"
        if result:
            cursor.execute(
                "UPDATE conversation_state SET chat_name = ?, state = ? WHERE id = ?",
                (chat_name, state_json, result[0])
            )
        else:
            cursor.execute(
                "INSERT INTO conversation_state (username, session_id, state, chat_name) VALUES (?, ?, ?, ?)",
                (username, session_id, state_json, chat_name)
            )
        self.conn.commit()

    def load_state(self, username: str, session_id: str) -> list:
        return get_chat_history(username, session_id)

    def get_all_metadata(self, username: str):
        cursor = self.conn.cursor()
        cursor.execute(
            """
            SELECT session_id, chat_name, MAX(timestamp) as last_ts
            FROM conversation_state
            WHERE username = ?
            GROUP BY session_id
            ORDER BY last_ts DESC
            """, (username,)
        )
        rows = cursor.fetchall()
        updated_rows = []
        for sid, chat_name, last_ts in rows:
            if chat_name in (None, ""):
                cursor.execute(
                    """
                    SELECT content
                    FROM chat_history
                    WHERE username = ? AND session_id = ? AND role = 'user'
                    ORDER BY id ASC
                    LIMIT 1
                    """, (username, sid)
                )
                result = cursor.fetchone()
                if result and result[0]:
                    words = result[0].split()
                    derived_name = " ".join(words[:5]) if len(words) >= 5 else result[0]
                else:
                    derived_name = "New chat"
                updated_rows.append((sid, derived_name, last_ts))
            else:
                updated_rows.append((sid, chat_name, last_ts))
        return updated_rows

memory_saver = MemorySaver(st.session_state.db_conn)

# ============================
# PAGE CONFIG & STYLING
# ============================
st.set_page_config(page_title="LearnMind", page_icon="📚", layout="wide")

COURSES = {
    "نظم المعلومات الجغرافية": ("GIS", "#1a9e8f"),
    "مبادئ الاتصالات": ("Communications", "#e07b39"),
    "التقنيات الحديثة وعلم البيانات": ("Data science", "#3355d6"),
}
SUGGESTIONS = [
    ("ما قيمة معامل صلة الجوار لجرائم سرقة السيارات بمدينة الرياض؟", "نظم المعلومات الجغرافية"),
    ("ما التقنية التي يستند إليها نظام تيترا في إدارة الاتصال؟", "مبادئ الاتصالات"),
    ("ما المكونات الفرعية الرئيسية لوحدة المعالجة المركزية (CPU)؟", "التقنيات الحديثة وعلم البيانات"),
]
LOGO = (
    "<svg viewBox='0 0 32 32' width='30' height='30' aria-hidden='true'>"
    "<rect width='32' height='32' rx='8' fill='#1e36a8'/>"
    "<path d='M10 9v14h7' stroke='#fff' stroke-width='3' fill='none' stroke-linecap='round' stroke-linejoin='round'/>"
    "<path d='M15.5 18h8.5' stroke='#ffe45c' stroke-width='5' stroke-linecap='round'/></svg>"
)

TOKENS = Path(__file__).parent.joinpath("site", "tokens.css").read_text(encoding="utf-8")
st.markdown(f"""<style>
{TOKENS}
:root {{ color-scheme: light; }}
html, body, .stApp, button, input, textarea, [data-testid="stMarkdownContainer"] {{ font-family: var(--font-ui); }}
[data-testid="stIconMaterial"] {{ font-family: "Material Symbols Rounded" !important; }}
[data-testid="stDecoration"] {{ display: none; }}
header[data-testid="stHeader"] {{ background: transparent; }}
[data-testid="stMainBlockContainer"] {{ max-width: 860px; padding-top: 2.5rem; padding-bottom: 7rem; }}
h1, h2, h3 {{ font-family: var(--font-ui) !important; letter-spacing: -0.02em; }}

/* buttons */
button[data-testid="stBaseButton-primary"], button[data-testid="stBaseButton-primaryFormSubmit"] {{
  border-radius: var(--r-control); min-height: 44px; font-weight: 500; box-shadow: 0 1px 0 rgba(255,255,255,.18) inset, 0 6px 16px -8px rgba(30,54,168,.7); }}
button[data-testid="stBaseButton-secondary"] {{ border-radius: var(--r-control); min-height: 44px; }}
[data-testid="stTextInputRootElement"] {{ border-radius: var(--r-control); }}
button[data-variant=pills] {{ border-radius: var(--r-control); min-height: 36px; }}

/* auth */
.lm-brand {{ position: relative; isolation: isolate; overflow: hidden; background: var(--lapis-deep); color: #fff; border-radius: var(--r-sheet);
  padding: 36px 36px 32px; min-height: 540px; display: flex; flex-direction: column; gap: 18px; box-shadow: var(--shadow-sheet); }}
.lm-brand::before {{ content: ""; position: absolute; inset: 0; z-index: -1; background: var(--lattice) 0 0 / 56px 56px; opacity: .07; }}
.lm-brand::after {{ content: ""; position: absolute; inset: -40% -30% auto auto; width: 80%; height: 80%; z-index: -1;
  background: radial-gradient(closest-side, rgba(70,100,255,.55), transparent); }}
.lm-brand .ar {{ font-family: var(--font-book); font-size: 1.5rem; color: var(--mark-solid); margin: 0; line-height: 1.6; }}
.lm-brand .word {{ display: flex; align-items: center; gap: 10px; font-weight: 600; font-size: 1.15rem; }}
.lm-brand h1 {{ color: #fff; font-size: clamp(1.8rem, 3vw, 2.4rem); line-height: 1.1; letter-spacing: -.025em; font-weight: 600; margin: 0; padding: 0; }}
.lm-brand p {{ color: rgba(255,255,255,.84); margin: 0; }}
.lm-brand ul {{ list-style: none; padding: 0; margin: 8px 0 0; display: grid; gap: 10px; }}
.lm-brand li {{ display: grid; grid-template-columns: 10px 1fr auto; align-items: center; gap: 12px; font-size: .95rem; margin: 0;
  padding: 10px 0; border-top: 1px solid rgba(255,255,255,.18); }}
.lm-brand li span[dir] {{ color: rgba(255,255,255,.72); }}
.lm-brand .lm-dot {{ box-shadow: 0 0 0 2px #fff; }}
.lm-dot {{ width: 10px; height: 10px; border-radius: 50%; flex: none; display: inline-block; }}
.lm-form-head h2 {{ font-size: 1.7rem; font-weight: 600; margin: 0; padding: 0; }}
.lm-form-head p {{ color: var(--ink-2); margin: 4px 0 8px; }}
[data-testid="stForm"] {{ border: 1px solid var(--line); border-radius: var(--r-sheet); padding: 24px; background: var(--paper); box-shadow: 0 1px 2px rgba(11,19,48,.04), 0 20px 40px -28px rgba(11,19,48,.3); }}

/* sidebar */
[data-testid="stSidebar"] .lm-side-brand {{ display: flex; align-items: center; gap: 10px; font-weight: 600; font-size: 1.1rem; margin: -8px 0 18px; }}
[data-testid="stSidebar"] .lm-side-label {{ color: #a9b3c7; font-size: .82rem; margin: 22px 0 6px; }}
[data-testid="stSidebar"] [data-testid="stRadioOption"] {{ padding: 9px 12px; border-radius: 8px; margin: 0; width: 100% !important; max-width: none; flex: 1 1 auto; box-sizing: border-box; cursor: pointer; }}
[data-testid="stSidebar"] [data-testid="stRadioOption"] > div > div:first-child {{ display: none; }}
[data-testid="stSidebar"] [data-testid="stRadioOption"]:hover {{ background: #131c3d; }}
[data-testid="stSidebar"] [data-testid="stRadioOption"][data-selected="true"] {{ background: #18224a; box-shadow: inset 2px 0 0 var(--mark-solid); }}
[data-testid="stSidebar"] [data-testid="stRadioOption"]:has(input:focus-visible) {{ outline: 2px solid var(--mark); }}
[data-testid="stSidebar"] [data-testid="stRadioGroup"] {{ gap: 2px; width: 100%; align-items: stretch; }}
[data-testid="stChatMessage"]:not(:has(.lm-u)) {{ flex-direction: row-reverse; }}
[data-testid="stSidebar"] [data-testid="stElementContainer"]:has([data-testid="stRadio"]),
[data-testid="stSidebar"] [data-testid="stRadio"], [data-testid="stSidebar"] [data-testid="stRadio"] > div,
[data-testid="stSidebar"] [data-testid="stRadioGroup"] > div {{ width: 100% !important; }}
[data-testid="stSidebar"] [data-testid="stRadioOption"] p {{ font-size: .92rem; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; max-width: 230px; }}
.lm-user {{ display: flex; align-items: center; gap: 10px; color: #eef1f8; font-size: .92rem; margin-top: 28px; }}
.lm-user b {{ width: 30px; height: 30px; border-radius: 8px; background: #1e36a8; display: grid; place-items: center; font-weight: 600; }}

/* main */
.lm-top {{ display: flex; flex-direction: column; gap: 2px; margin-bottom: 8px; }}
.lm-top h1 {{ font-size: 1.5rem; font-weight: 600; margin: 0; padding: 0; }}
.lm-top p {{ color: var(--ink-2); margin: 0; font-size: .92rem; }}
.lm-empty {{ position: relative; isolation: isolate; text-align: right; padding: 64px 0 28px; margin-bottom: 8px; }}
.lm-empty::before {{ content: ""; position: absolute; inset: 0 -40px; z-index: -1; opacity: .16;
  background: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' width='56' height='56' viewBox='0 0 56 56'%3E%3Cg fill='none' stroke='%231e36a8' stroke-width='1'%3E%3Crect x='16' y='16' width='24' height='24'/%3E%3Crect x='16' y='16' width='24' height='24' transform='rotate(45 28 28)'/%3E%3Cpath d='M0 0l8 8M56 0l-8 8M0 56l8-8M56 56l-8-8'/%3E%3C/g%3E%3C/svg%3E") 0 0 / 56px 56px;
  -webkit-mask: radial-gradient(70% 90% at 80% 40%, #000, transparent); mask: radial-gradient(70% 90% at 80% 40%, #000, transparent); }}
.lm-empty h2 {{ font-family: var(--font-book) !important; font-size: clamp(2.4rem, 5.4vw, 3.9rem); font-weight: 700; line-height: 1.45; padding: 0; margin: 0; letter-spacing: 0; color: var(--ink); }}
.lm-empty h2 span {{ color: var(--lapis); }}
.lm-empty mark {{ background: linear-gradient(transparent 58%, var(--mark-solid) 58%, var(--mark-solid) 92%, transparent 92%) no-repeat right / 0 100%;
  color: inherit; padding: 0 .08em; animation: lm-hl 1s .35s cubic-bezier(.6,0,.2,1) forwards; }}
@keyframes lm-hl {{ to {{ background-size: 100% 100%; }} }}
@media (prefers-reduced-motion: reduce) {{ .lm-empty mark {{ animation: none; background-size: 100% 100%; }} }}
.lm-empty p {{ color: var(--ink-2); margin: 14px 0 0; max-width: 52ch; direction: ltr; text-align: left; }}
.lm-empty .lm-rule {{ display: flex; align-items: center; gap: 14px; direction: ltr; margin-top: 40px; color: var(--ink-3); font-size: .85rem; }}
.lm-empty .lm-rule::after {{ content: ""; flex: 1; border-top: 1px solid var(--line); }}
[class*="st-key-suggest_"] button {{ direction: rtl; display: flex; flex-direction: column; align-items: stretch; justify-content: space-between; gap: 18px;
  width: 100%; min-height: 168px; padding: 14px 18px 18px; text-align: right; border-radius: var(--r-control);
  border: 1px solid var(--line); border-top: 3px solid var(--c); background: var(--paper);
  box-shadow: 0 1px 2px rgba(11,19,48,.05); transition: border-color .15s, box-shadow .15s, transform .15s; }}
[class*="st-key-suggest_"] button::before {{ content: var(--course); font-family: var(--font-book); font-size: .95rem; color: var(--ink-3);
  display: flex; align-items: center; gap: 8px; }}
[class*="st-key-suggest_"] button > div {{ width: 100%; justify-content: flex-start; }}
[class*="st-key-suggest_"] button p {{ font-size: 1.02rem; line-height: 1.75; font-weight: 500; color: var(--ink); text-align: right;
  white-space: normal; overflow: visible; text-overflow: clip; }}
[class*="st-key-suggest_"] button div {{ white-space: normal; overflow: visible; }}
[class*="st-key-suggest_"] button:hover {{ border-color: var(--c); box-shadow: 0 14px 30px -20px rgba(11,19,48,.55); transform: translateY(-2px); }}
[class*="st-key-suggest_"] button:hover p {{ color: var(--lapis); }}
[class*="st-key-suggest_"] button:focus-visible {{ outline: 2px solid var(--lapis); outline-offset: 2px; }}
@media (max-width: 640px) {{ [class*="st-key-suggest_"] button {{ min-height: 0; gap: 8px; }} .lm-empty {{ padding-top: 36px; }} }}
.st-key-courses button[data-variant=pills] {{ gap: 8px; }}
.st-key-courses button[data-variant=pills]::before {{ content: ""; width: 9px; height: 9px; border-radius: 50%; background: var(--c); flex: none; order: 2; }}
.st-key-courses button[data-variant=pills][aria-pressed=true] {{ background: color-mix(in srgb, var(--c) 12%, var(--paper)); border-color: var(--c); color: var(--ink); }}

/* chat */
[data-testid="stChatMessage"] {{ background: transparent; padding: 6px 0; gap: 12px; }}
[data-testid="stChatMessageContent"] {{ direction: rtl; text-align: right; line-height: 2; font-size: 1.05rem; }}
[data-testid="stChatMessageAvatarCustom"] {{ border-radius: 8px; background: var(--lapis-wash); color: var(--lapis); }}
[data-testid="stChatMessage"]:has(.lm-u) [data-testid^="stChatMessageAvatar"],
[data-testid="stElementContainer"]:has(.lm-u) {{ display: none; }}
[data-testid="stChatMessage"]:has(.lm-u) {{ justify-content: flex-end; }}
[data-testid="stChatMessage"]:has(.lm-u) [data-testid="stChatMessageContent"] {{
  flex: 0 1 auto; width: auto; max-width: 80%; margin: 0 0 0 auto !important; background: var(--lapis); color: #fff; padding: 10px 18px; border-radius: 12px 12px 3px 12px; box-shadow: 0 8px 20px -12px rgba(30,54,168,.7); }}
[data-testid="stChatMessage"]:has(.lm-u) [data-testid="stChatMessageContent"] * {{ color: #fff; }}
[data-testid="stChatInput"] textarea {{ direction: rtl; text-align: right; font-size: 16px; }}
[data-testid="stChatInput"] > div {{ border-radius: var(--r-sheet); box-shadow: 0 10px 30px -18px rgba(11,19,48,.45); }}
[data-testid="stBottomBlockContainer"] {{ max-width: 860px; }}
</style>""", unsafe_allow_html=True)

# Course colours for the course pills and the suggested-question cards
st.markdown(
    "<style>"
    + "".join(
        f".st-key-courses button[data-variant=pills]:nth-of-type({n}) {{ --c: {c}; }}"
        for n, (_, c) in enumerate(COURSES.values(), start=1)
    )
    + "".join(
        f".st-key-suggest_{i} {{ --c: {COURSES[course][1]}; --course: \"{course}\"; }}"
        for i, (_, course) in enumerate(SUGGESTIONS)
    )
    + "</style>",
    unsafe_allow_html=True,
)

# ============================
# DATABASE AUTHENTICATION
# ============================
def check_user_credentials(username: str, password: str) -> bool:
    cursor = st.session_state.db_conn.cursor()
    cursor.execute(
        "SELECT 1 FROM users WHERE username = ? AND password = ?",
        (username, password)
    )
    return cursor.fetchone() is not None

def register_new_user(username: str, password: str) -> bool:
    cursor = st.session_state.db_conn.cursor()
    try:
        cursor.execute(
            "INSERT INTO users (username, password) VALUES (?, ?)",
            (username, password)
        )
        st.session_state.db_conn.commit()
        return True
    except sqlite3.IntegrityError:
        st.session_state.db_conn.rollback()
        return False

# ============================
# AUTHENTICATION UI
# ============================
def show_auth_ui():
    st.markdown(
        "<style>[data-testid='stMainBlockContainer'] { max-width: 1080px; padding-top: 2.5rem; }</style>",
        unsafe_allow_html=True,
    )
    if st.button("Back to the overview", type="tertiary", icon=":material/arrow_back:"):
        st.session_state.show_auth = False
        st.query_params.clear()
        st.rerun()
    left, right = st.columns([5, 6], gap="large")
    with left:
        courses = "".join(
            f"<li><span class='lm-dot' style='background:{c}'></span>{en}<span dir='rtl' lang='ar'>{ar}</span></li>"
            for ar, (en, c) in COURSES.items()
        )
        st.markdown(
            f"""<div class="lm-brand">
              <div class="word">{LOGO} LearnMind</div>
              <p class="ar" dir="rtl" lang="ar" style="margin-top:auto">اسأل كتابك، والإجابة من صفحاته</p>
              <h1>Study your course books in Arabic, with answers drawn only from their pages.</h1>
              <p>Ask a question and LearnMind answers from the passages it finds in these books:</p>
              <ul>{courses}</ul>
            </div>""",
            unsafe_allow_html=True,
        )
    with right:
        st.markdown(
            "<div class='lm-form-head'><h2>Welcome</h2>"
            "<p>Log in to pick up your conversations, or create an account to start one.</p></div>",
            unsafe_allow_html=True,
        )
        login_tab, create_tab = st.tabs(["Log in", "Create account"])

        with login_tab:
            with st.form("login"):
                login_username = st.text_input("Username", key="login_username")
                login_password = st.text_input("Password", type="password", key="login_password")
                if st.form_submit_button("Log in", type="primary", width="stretch"):
                    if check_user_credentials(login_username, login_password):
                        st.session_state.authenticated = True
                        st.session_state.username = login_username
                        st.rerun()
                    else:
                        st.error("Username or password is incorrect.")

        with create_tab:
            with st.form("create"):
                new_username = st.text_input("Choose a username", key="new_username")
                new_password = st.text_input("Choose a password", type="password", key="new_password")
                if st.form_submit_button("Create account", type="primary", width="stretch"):
                    if not (new_username and new_password):
                        st.warning("Enter both a username and a password.")
                    elif register_new_user(new_username, new_password):
                        st.success("Account created. Log in with your new username.")
                    else:
                        st.error("That username is taken. Choose another.")

# ============================
# LANDING PAGE (site/index.html, shown before login)
# ============================
SITE = Path(__file__).parent / "site"


@st.cache_data(show_spinner=False)
def build_landing(stamp: tuple) -> str:
    """Inline the landing page's stylesheet and screenshot so it renders inside the app.

    `stamp` holds the files' modification times, so edits to site/ show up on the next rerun.
    """
    page = (SITE / "index.html").read_text(encoding="utf-8")
    page = page.replace('<link rel="stylesheet" href="tokens.css">', f"<style>{TOKENS}</style>")
    shot = SITE / "app-chat.png"
    if shot.exists():
        data = base64.b64encode(shot.read_bytes()).decode("ascii")
        page = page.replace('src="app-chat.png"', f'src="data:image/png;base64,{data}"')
    return page.replace("<body>", '<body data-host="streamlit">', 1)


def show_landing():
    st.markdown(
        """<style>
        header[data-testid="stHeader"] { display: none; }
        [data-testid="stMainBlockContainer"] { padding: 0; max-width: none; }
        .st-key-landing iframe { position: fixed; inset: 0; width: 100vw; height: 100vh; border: 0; z-index: 990; }
        .st-key-enter { position: fixed; z-index: 1000; top: 14px; width: auto;
          right: calc(max(0px, (100vw - 1240px) / 2) + clamp(20px, 4vw, 48px) + 8px); }
        .st-key-enter button { min-height: 40px; padding: 0 18px; border-radius: 8px; font-weight: 500;
          background: #ffe45c !important; color: #0d1747 !important; border: 0 !important; box-shadow: 0 6px 18px -8px rgba(0,0,0,.5); }
        .st-key-enter button:hover { background: #fff !important; }
        .st-key-enter button p { font-size: .9rem; }
        </style>""",
        unsafe_allow_html=True,
    )
    files = [SITE / "index.html", SITE / "tokens.css", SITE / "app-chat.png"]
    stamp = tuple(f.stat().st_mtime if f.exists() else 0 for f in files)
    with st.container(key="landing"):
        st.iframe(build_landing(stamp), height=800)
    with st.container(key="enter"):
        if st.button("Open the app", type="primary"):
            st.session_state.show_auth = True
            st.rerun()


if not st.session_state.authenticated:
    if not st.session_state.get("show_auth") and st.query_params.get("view") != "app":
        show_landing()
        st.stop()
    show_auth_ui()
    st.stop()

# ============================
# SIDEBAR: Conversations, About, Log out
# ============================
with st.sidebar:
    st.markdown(f"<div class='lm-side-brand'>{LOGO} LearnMind</div>", unsafe_allow_html=True)

    if st.button("New chat", type="primary", icon=":material/add:", width="stretch"):
        new_session_id = str(uuid.uuid4())
        st.session_state.session_id = new_session_id
        st.session_state[f"messages_{new_session_id}"] = []
        memory_saver.save_metadata(st.session_state.username, new_session_id, chat_name="")

    st.markdown("<p class='lm-side-label'>Conversations</p>", unsafe_allow_html=True)
    conversations = memory_saver.get_all_metadata(st.session_state.username)
    if conversations:
        conv_dict = {sid: (chat_name if chat_name else sid[:8]) for sid, chat_name, _ in conversations}
        conv_keys = list(conv_dict.keys())
        current_idx = conv_keys.index(st.session_state.session_id) if st.session_state.session_id in conv_keys else 0
        selected_sid = st.radio("Conversations", options=conv_keys, format_func=lambda x: conv_dict[x],
                                index=current_idx, label_visibility="collapsed")
        if selected_sid != st.session_state.session_id:
            st.session_state.session_id = selected_sid
            st.session_state[f"messages_{selected_sid}"] = memory_saver.load_state(st.session_state.username, selected_sid)
    else:
        st.caption("Your conversations will appear here after you ask your first question.")

    with st.expander("About LearnMind"):
        st.markdown("""
LearnMind answers questions about three course books, in Arabic, using only what is written in them.

It rewrites your question, finds the 10 closest passages in the books, and writes its answer from those passages. Choose one or more courses above the chat to search only in them.

Conversations are saved to your account, so you can return to them later.
        """)

    st.markdown(
        f"<div class='lm-user'><b>{html.escape(st.session_state.username[:1].upper())}</b>"
        f"{html.escape(st.session_state.username)}</div>",
        unsafe_allow_html=True,
    )
    if st.button("Log out", type="tertiary", icon=":material/logout:"):
        st.session_state.authenticated = False
        st.session_state.username = None
        keys_to_clear = [
            k for k in st.session_state.keys()
            if k.startswith("messages_")
            or k in ("session_id", "chat_metadata", "messages", "educational_material")
        ]
        for k in keys_to_clear:
            del st.session_state[k]
        st.session_state.session_id = str(uuid.uuid4())
        st.rerun()

# ============================
# MAIN CHAT INTERFACE
# ============================
if not st.session_state.rag_initialized:
    with st.spinner("Loading the course books…"):
        asyncio.run(initialize_rag())
    st.session_state.rag_initialized = True

session_key = f"messages_{st.session_state.session_id}"
if session_key not in st.session_state:
    st.session_state[session_key] = memory_saver.load_state(st.session_state.username, st.session_state.session_id)

st.markdown(
    "<div class='lm-top'><h1>LearnMind</h1><p>Answers come only from the courses you select.</p></div>",
    unsafe_allow_html=True,
)
top_left, top_right = st.columns([5, 1], vertical_alignment="bottom")
with top_left:
    selected_materials = st.pills(
        "Search in",
        key="courses",
        options=list(COURSES),
        selection_mode="multi",
        help="Leave all unselected to search every course.",
    ) or []
with top_right:
    if st.button("Clear chat", type="tertiary", icon=":material/restart_alt:"):
        st.session_state.session_id = str(uuid.uuid4())
        session_key = f"messages_{st.session_state.session_id}"
        st.session_state[session_key] = []

messages = st.session_state[session_key]
col_prompt = st.chat_input("اكتب سؤالك هنا…") or st.session_state.pop("pending_question", None)

if not messages and not col_prompt:
    st.markdown(
        "<div class='lm-empty' dir='rtl' lang='ar'>"
        "<h2><span>اسأل كتابك،</span><br><mark>والإجابة من صفحاته</mark></h2>"
        "<p>Type a question in Arabic. LearnMind searches the course books and answers only from the passages it finds.</p>"
        "<div class='lm-rule'>Or start with a question from each book</div></div>",
        unsafe_allow_html=True,
    )
    for i, (col, (q, _)) in enumerate(zip(st.columns(len(SUGGESTIONS), gap="small"), SUGGESTIONS)):
        with col:
            if st.button(q, key=f"suggest_{i}", width="stretch"):
                st.session_state.pending_question = q
                st.rerun()

for message in messages:
    with st.chat_message(message["role"], avatar=":material/person:" if message["role"] == "user" else ":material/auto_stories:"):
        if message["role"] == "user":
            st.markdown("<span class='lm-u'></span>", unsafe_allow_html=True)
        st.write(message["content"])

if col_prompt:
    messages.append({"role": "user", "content": col_prompt})
    save_message(st.session_state.username, st.session_state.session_id, "user", col_prompt)
    with st.chat_message("user", avatar=":material/person:"):
        st.markdown("<span class='lm-u'></span>", unsafe_allow_html=True)
        st.write(col_prompt)

    with st.chat_message("assistant", avatar=":material/auto_stories:"):
        with st.spinner("جاري البحث في الكتب…"):
            result = sync_rag_interface(col_prompt, st.session_state.session_id, messages, educational_material=selected_materials)
            assistant_response = result.get("text", "لم يتم توليد رد.")
        st.write(assistant_response)

    messages.append({"role": "assistant", "content": assistant_response})
    save_message(st.session_state.username, st.session_state.session_id, "assistant", assistant_response)

    user_msgs = [m for m in messages if m["role"] == "user"]
    if len(user_msgs) == 1:
        words = col_prompt.split()
        chat_name = " ".join(words[:5]) if len(words) >= 5 else col_prompt
        memory_saver.save_metadata(st.session_state.username, st.session_state.session_id, chat_name, state=messages)
        st.rerun()
    else:
        memory_saver.save_state(st.session_state.username, st.session_state.session_id, messages)
