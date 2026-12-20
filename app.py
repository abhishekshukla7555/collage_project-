"""CampusMind: College AI Assistant (Streamlit frontend).

Run:  streamlit run app.py
"""
import streamlit as st

import auth
import config
import db
import llm
import rag

st.set_page_config(page_title="CampusMind", page_icon="🎓", layout="wide")


@st.cache_resource
def setup():
    """Sirf ek baar: database tables banao aur sample knowledge base daalo."""
    db.init_db()
    rag.seed_sample_data()
    return True


setup()

EXAMPLES = {
    "General": [
        "Explain recursion in simple words",
        "Give me tips to prepare for exams",
        "Write a short email to my professor asking for leave",
    ],
    "My Document": [
        "Summarize this document",
        "List the key points",
        "What are the important dates or deadlines?",
    ],
    "Chatbot": [
        "What documents are needed for admission?",
        "What is the attendance rule for exams?",
        "Tell me about hostel facilities",
    ],
    "Assistant": [
        "Calculate total fee for MCA with hostel",
        "Show latest college notices",
        "Summarize my uploaded document",
        "My name is Rahul and I study BCA 2nd year, remember it",
    ],
}


# ============================================================ login / signup
def auth_page():
    st.title("🎓 CampusMind")
    st.caption(f"AI Chatbot & Assistant for {config.COLLEGE_NAME}")
    left, mid, right = st.columns([1, 2, 1])
    with mid:
        tab_login, tab_signup = st.tabs(["🔑 Login", "📝 Sign up"])

        with tab_login:
            with st.form("login_form"):
                email = st.text_input("Email", key="login_email")
                password = st.text_input("Password", type="password", key="login_password")
                submitted = st.form_submit_button("Login", use_container_width=True)
            if submitted:
                ok, msg, user = auth.login(email, password)
                if ok:
                    st.session_state.user = user
                    st.session_state.conv_id = None
                    st.rerun()
                else:
                    st.error(msg)

        with tab_signup:
            with st.form("signup_form"):
                name = st.text_input("Full name", key="signup_name")
                email = st.text_input("Email", key="signup_email")
                password = st.text_input("Password (min 6 characters)", type="password", key="signup_password")
                confirm = st.text_input("Confirm password", type="password", key="signup_confirm")
                submitted = st.form_submit_button("Create account", use_container_width=True)
            if submitted:
                if password != confirm:
                    st.error("Dono passwords same hone chahiye.")
                else:
                    ok, msg, user = auth.signup(name, email, password)
                    if ok:
                        st.session_state.user = user
                        st.session_state.conv_id = None
                        st.rerun()
                    else:
                        st.error(msg)
        st.info("Pehla account automatically **admin** ban jaata hai (documents upload kar sakta hai).")


# ============================================================ chat
def render_message(msg):
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        meta = msg.get("meta") or {}
        if msg["role"] == "assistant":
            if meta.get("mode"):
                st.caption(f"Mode: {meta['mode']}")
            if meta.get("tools"):
                with st.expander(f"🛠 Tools used ({len(meta['tools'])})"):
                    for t in meta["tools"]:
                        st.markdown(f"**{t['name']}**  `{t['args']}`")
                        st.code(t["result"], language="json")
            if meta.get("sources"):
                with st.expander(f"📚 Sources ({len(meta['sources'])})"):
                    for s in meta["sources"]:
                        st.markdown(f"**{s['source']}** (page {s['page']})")
                        st.caption(s["text"])


def chat_text(messages):
    lines = [f"CampusMind chat export - {config.COLLEGE_NAME}", ""]
    for m in messages:
        who = "You" if m["role"] == "user" else "CampusMind"
        lines.append(f"{who}: {m['content']}")
        lines.append("")
    return "\n".join(lines)


def my_documents_panel(user, open_when_empty=True):
    """Personal documents upload + list + (optional) kis document se baat karni hai. doc_id return karta hai."""
    uid = user["id"]
    for kind, text in st.session_state.pop("doc_flash", []):
        (st.success if kind == "ok" else st.error)(text)

    docs = db.list_documents(user_id=uid)
    with st.expander(f"📎 My documents ({len(docs)})", expanded=open_when_empty and not docs):
        st.caption("Yahan upload kiya document sirf aapko dikhta hai. Upload karo, phir niche us par chat karo.")
        up_key = f"mydoc_upload_{st.session_state.get('upload_n', 0)}"
        files = st.file_uploader(
            "PDF / TXT / MD files", type=["pdf", "txt", "md"], accept_multiple_files=True, key=up_key
        )
        if files and st.button("➕ Add document", type="primary", key="add_mydoc"):
            flash = []
            count = len(docs)
            for f in files:
                if count >= config.MAX_PERSONAL_DOCS:
                    flash.append(("err", f"Max {config.MAX_PERSONAL_DOCS} documents allowed. Pehle koi delete karo."))
                    break
                if f.size > config.MAX_UPLOAD_MB * 1024 * 1024:
                    flash.append(("err", f"{f.name}: file {config.MAX_UPLOAD_MB} MB se badi hai."))
                    continue
                try:
                    n = rag.ingest(f.name, f.getvalue(), uid, private=True)
                    flash.append(("ok", f"{f.name}: add ho gaya ({n} chunks). Ab niche sawal pucho!"))
                    count += 1
                except Exception as e:
                    flash.append(("err", f"{f.name}: {e}"))
            st.session_state.doc_flash = flash
            st.session_state.upload_n = st.session_state.get("upload_n", 0) + 1
            st.rerun()
        for d in docs:
            c1, c2 = st.columns([5, 1])
            c1.write(f"📄 **{d['filename']}**  ·  {d['chunk_count']} chunks  ·  {d['created_at'][:10]}")
            if c2.button("Delete", key=f"delmydoc_{d['id']}"):
                db.delete_document(d["id"], uid)
                st.rerun()

    if len(docs) > 1:
        options = {"All my documents": None}
        options.update({f"{d['filename']} (#{d['id']})": d["id"] for d in docs})
        choice = st.selectbox("Kis document se baat karni hai?", list(options), key="mydoc_choice")
        return options[choice]
    return docs[0]["id"] if docs else None


def chat_page(user):
    uid = user["id"]
    conv_id = st.session_state.get("conv_id")
    if conv_id and not db.conversation_belongs_to(conv_id, uid):
        conv_id = st.session_state.conv_id = None

    with st.sidebar:
        st.divider()
        mode = st.radio(
            "AI Mode",
            ["General", "My Document", "Chatbot", "Assistant"],
            help="General = normal chat. My Document = apna upload kiya document. Chatbot = college documents pehle, baaki sawal normal. Assistant = tools + memory + aapke document par kaam.",
        )
        st.caption(
            {
                "General": "💬 Normal chat: kuch bhi pucho (padhai, coding, writing)",
                "My Document": "📎 Apna document upload karo aur us par chat karo",
                "Chatbot": "📚 College sawal documents se (sources ke saath), baaki normal jawab",
                "Assistant": "🛠 Tools + memory + aapka upload kiya document (My documents)",
            }[mode]
        )
        if st.button("➕ New chat", use_container_width=True):
            st.session_state.conv_id = None
            st.rerun()
        st.markdown("**Your chats**")
        for c in db.list_conversations(uid)[:15]:
            label = ("▶ " if c["id"] == conv_id else "") + c["title"]
            if st.button(label, key=f"conv_{c['id']}", use_container_width=True):
                st.session_state.conv_id = c["id"]
                st.rerun()
        if conv_id and st.button("🗑 Delete this chat", use_container_width=True):
            db.delete_conversation(conv_id, uid)
            st.session_state.conv_id = None
            st.rerun()

    st.title("💬 Chat")
    if not config.OPENROUTER_API_KEY:
        st.warning("OpenRouter API key set nahi hai. `.env` file mein `OPENROUTER_API_KEY` daalo.")

    doc_id = None
    if mode in ("My Document", "Assistant"):
        doc_id = my_documents_panel(user, open_when_empty=(mode == "My Document"))

    messages = db.get_messages(conv_id) if conv_id else []
    for m in messages:
        render_message(m)

    if not messages:
        st.markdown(f"### Namaste {user['name']}! 👋")
        st.write("Neeche se sawal chuno ya apna sawal likho.")
        cols = st.columns(len(EXAMPLES[mode]))
        for col, example in zip(cols, EXAMPLES[mode]):
            if col.button(example, key=f"ex_{example}", use_container_width=True):
                st.session_state.pending_prompt = example
                st.rerun()
    else:
        st.download_button(
            "⬇ Export chat", chat_text(messages), file_name="campusmind_chat.txt", key="export_chat"
        )

    prompt = st.chat_input("Apna sawal likho...") or st.session_state.pop("pending_prompt", None)
    if prompt:
        prompt = prompt.strip()[:2000]
        if not conv_id:
            conv_id = db.create_conversation(uid, prompt[:40])
            st.session_state.conv_id = conv_id
        db.add_message(conv_id, "user", prompt)
        with st.chat_message("user"):
            st.markdown(prompt)
        with st.chat_message("assistant"):
            with st.spinner("Soch raha hoon..."):
                result = llm.generate_reply(mode, db.get_messages(conv_id), user, doc_id=doc_id)
        db.add_message(
            conv_id,
            "assistant",
            result["reply"],
            {"sources": result["sources"], "tools": result["tools"], "mode": mode},
        )
        st.rerun()


# ============================================================ knowledge base (RAG)
def knowledge_page(user):
    st.title("📚 Knowledge Base (RAG)")
    st.write(
        "Chatbot mode in documents se jawab deta hai. Documents tukdon (chunks) mein "
        "tootke index hote hain, aur sawal aane pe sabse relevant chunks nikalte hain."
    )

    if user["role"] == "admin":
        st.subheader("Upload documents (admin)")
        files = st.file_uploader(
            "PDF / TXT / MD files", type=["pdf", "txt", "md"], accept_multiple_files=True
        )
        if files and st.button("Add to knowledge base", type="primary"):
            for f in files:
                try:
                    n = rag.ingest(f.name, f.getvalue(), user["id"])
                    st.success(f"{f.name}: {n} chunks add hue.")
                except Exception as e:
                    st.error(f"{f.name}: {e}")
    else:
        st.info(
            "College ke shared documents sirf admin upload kar sakta hai. "
            "Apna personal document chahiye? Chat page pe **My Document** mode chuno."
        )

    st.subheader("Documents")
    docs = db.list_documents()
    if not docs:
        st.write("Abhi koi document nahi hai.")
    for d in docs:
        c1, c2 = st.columns([5, 1])
        c1.write(f"📄 **{d['filename']}**  ·  {d['chunk_count']} chunks  ·  {d['created_at'][:10]}")
        if user["role"] == "admin" and c2.button("Delete", key=f"deldoc_{d['id']}"):
            db.delete_document(d["id"])
            st.rerun()

    st.subheader("🔍 Test retrieval")
    q = st.text_input("Koi sawal likho aur dekho kaunse chunks milte hain")
    if q:
        results = rag.search(q)
        if not results:
            st.warning("Koi relevant chunk nahi mila.")
        for r in results:
            with st.expander(f"{r['source']} · page {r['page']} · score {r['score']}"):
                st.write(r["text"])


# ============================================================ memory
def memory_page(user):
    st.title("🧠 Memory")
    st.write(
        "Assistant aapke baare mein important baatein yaad rakhta hai (naam, course, goals) "
        "aur har naye chat mein use karta hai. Yahan se aap dekh aur delete kar sakte ho."
    )
    with st.form("add_memory", clear_on_submit=True):
        fact = st.text_input("Kuch yaad rakhwana hai? (e.g. I study MCA 1st semester)")
        if st.form_submit_button("Save") and len(fact.strip()) >= 3:
            db.add_memory(user["id"], fact[:300])
            st.rerun()
    memories = db.list_memories(user["id"])
    if not memories:
        st.info("Abhi kuch save nahi hai. Assistant mode mein apne baare mein batao.")
    for m in memories:
        c1, c2 = st.columns([6, 1])
        c1.write(f"• {m['fact']}")
        if c2.button("Delete", key=f"mem_{m['id']}"):
            db.delete_memory(m["id"], user["id"])
            st.rerun()


# ============================================================ dashboard
def dashboard_page(user):
    st.title("📊 Dashboard")
    s = db.stats(user["id"])
    st.subheader("Your activity")
    a, b, c = st.columns(3)
    a.metric("My chats", s["my_conversations"])
    b.metric("My questions", s["my_messages"])
    c.metric("Memories", s["my_memories"])
    if user["role"] == "admin":
        st.subheader("Whole system (admin)")
        cols = st.columns(5)
        for col, (label, key) in zip(
            cols,
            [("Users", "users"), ("Chats", "conversations"), ("Messages", "messages"),
             ("Documents", "documents"), ("Chunks", "chunks")],
        ):
            col.metric(label, s[key])
    rows = db.messages_per_day(None if user["role"] == "admin" else user["id"])
    if rows:
        st.subheader("Questions per day")
        st.bar_chart({r["day"]: r["n"] for r in rows})


# ============================================================ about
def about_page():
    st.title("ℹ️ About CampusMind")
    st.markdown(
        f"""
**CampusMind** ek AI chatbot + assistant hai jo **{config.COLLEGE_NAME}** ke students ki help karta hai.

| Feature | Kaise kaam karta hai |
|---|---|
| Login / Sign up | SQLite + bcrypt (passwords hashed), pehla user admin |
| My Document mode | Apna PDF/TXT/MD upload karo (private) aur us par chat karo (RAG) |
| General mode | Normal chat: bina documents/tools ke, general LLM conversation |
| Chatbot mode | RAG: documents → chunks → TF-IDF index → top-k chunks → LLM jawab + sources |
| Assistant mode | Tool calling: LLM khud decide karta hai kaunsa tool chalana hai |
| Tools | document search, fee calculator, notices, calculator, date/time, memory save/recall |
| Memory | Short-term: chat history. Long-term: facts jo database mein save hote hain |
| Chat history | Har user ke multiple chats, export bhi |
| Dashboard | Usage stats aur charts |
"""
    )
    st.code(
        """User ──► Streamlit UI ──► llm.py ──┬─ Chatbot mode ──► rag.py (retrieve) ──► OpenRouter LLM
                                    └─ Assistant mode ─► OpenRouter LLM ⇄ tools.py (tool calls)
                         db.py (SQLite): users · chats · messages · memories · documents · chunks""",
        language="text",
    )
    st.caption(f"Model: {config.MODEL}  ·  LLM provider: OpenRouter")


# ============================================================ main
def main():
    user = st.session_state.get("user")
    if not user:
        auth_page()
        return

    with st.sidebar:
        st.markdown("## 🎓 CampusMind")
        st.markdown(f"👤 **{user['name']}** · `{user['role']}`")
        page = st.radio(
            "Menu",
            ["💬 Chat", "📚 Knowledge Base", "🧠 Memory", "📊 Dashboard", "ℹ️ About"],
            label_visibility="collapsed",
        )
        if st.button("🚪 Logout", use_container_width=True):
            for key in ("user", "conv_id", "pending_prompt"):
                st.session_state.pop(key, None)
            st.rerun()

    if page == "💬 Chat":
        chat_page(user)
    elif page == "📚 Knowledge Base":
        knowledge_page(user)
    elif page == "🧠 Memory":
        memory_page(user)
    elif page == "📊 Dashboard":
        dashboard_page(user)
    else:
        about_page()


main()
