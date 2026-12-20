"""Streamlit UI ka end-to-end test (AppTest): signup -> chat -> pages -> logout -> login."""
from pathlib import Path

import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

import db
import llm

APP = str(Path(__file__).resolve().parent.parent / "app.py")


def fake_reply(mode, history, user, client=None, doc_id=None):
    last = history[-1]["content"]
    return {
        "reply": f"[{mode}] answer to: {last}",
        "sources": [{"source": "sample_college_info.txt", "page": 1, "text": "Hostel fee is Rs 70,000"}],
        "tools": [{"name": "calculator", "args": "{}", "result": "{\"result\": 1}"}] if mode == "Assistant" else [],
    }


@pytest.fixture
def app(fresh_db, monkeypatch):
    st.cache_resource.clear()
    monkeypatch.setattr(llm, "generate_reply", fake_reply)
    at = AppTest.from_file(APP, default_timeout=30)
    at.run()
    assert not at.exception
    return at


def click(at, label):
    for b in at.button:
        if b.label == label:
            b.click().run()
            return
    raise AssertionError(f"button not found: {label}; have {[b.label for b in at.button]}")


def signup(at, name="Abhishek", email="a@b.com", pw="secret1"):
    at.text_input(key="signup_name").input(name)
    at.text_input(key="signup_email").input(email)
    at.text_input(key="signup_password").input(pw)
    at.text_input(key="signup_confirm").input(pw)
    click(at, "Create account")


def test_login_screen_first(app):
    assert [t.label for t in app.tabs] == ["🔑 Login", "📝 Sign up"]
    assert "user" not in app.session_state


def test_signup_password_mismatch(app):
    at = app
    at.text_input(key="signup_name").input("Abhishek")
    at.text_input(key="signup_email").input("a@b.com")
    at.text_input(key="signup_password").input("secret1")
    at.text_input(key="signup_confirm").input("different")
    click(at, "Create account")
    assert at.error and "user" not in at.session_state


def test_full_flow(app):
    at = app
    signup(at)
    assert at.session_state["user"]["role"] == "admin"
    assert not at.exception

    # Chat: pehla sawal -> conversation ban'ti hai, user + assistant message save hote hain
    at.sidebar.radio[1].set_value("Chatbot").run()
    at.chat_input[0].set_value("What is the hostel fee?").run()
    assert not at.exception
    uid = at.session_state["user"]["id"]
    convs = db.list_conversations(uid)
    assert len(convs) == 1 and convs[0]["title"].startswith("What is the hostel")
    msgs = db.get_messages(convs[0]["id"])
    assert [m["role"] for m in msgs] == ["user", "assistant"]
    assert msgs[1]["content"].startswith("[Chatbot]")
    assert msgs[1]["meta"]["sources"]

    # Assistant mode me tools ka record save hota hai
    at.sidebar.radio[1].set_value("Assistant").run()
    at.chat_input[0].set_value("2+2?").run()
    msgs = db.get_messages(at.session_state["conv_id"])
    assert msgs[-1]["content"].startswith("[Assistant]") and msgs[-1]["meta"]["tools"]

    # General mode: normal chat, na sources na tools
    at.sidebar.radio[1].set_value("General").run()
    at.chat_input[0].set_value("Explain recursion").run()
    msgs = db.get_messages(at.session_state["conv_id"])
    assert msgs[-1]["content"].startswith("[General]") and not msgs[-1]["meta"]["tools"]

    # My Document mode: upload panel dikhta hai, chat chalti hai
    at.sidebar.radio[1].set_value("My Document").run()
    assert not at.exception
    assert any("My documents" in e.label for e in at.expander)
    at.chat_input[0].set_value("Summarize this document").run()
    msgs = db.get_messages(at.session_state["conv_id"])
    assert msgs[-1]["content"].startswith("[My Document]")

    # Baaki pages crash nahi hone chahiye
    for page in ["📚 Knowledge Base", "🧠 Memory", "📊 Dashboard", "ℹ️ About", "💬 Chat"]:
        at.sidebar.radio[0].set_value(page).run()
        assert not at.exception, page

    # Logout aur wapas login
    click(at, "🚪 Logout")
    assert "user" not in at.session_state
    at.text_input(key="login_email").input("a@b.com")
    at.text_input(key="login_password").input("secret1")
    click(at, "Login")
    assert at.session_state["user"]["email"] == "a@b.com"


def test_wrong_login(app):
    at = app
    at.text_input(key="login_email").input("nobody@x.com")
    at.text_input(key="login_password").input("whatever")
    click(at, "Login")
    assert at.error and "user" not in at.session_state


def test_student_cannot_upload_documents(app):
    at = app
    signup(at, "Admin", "admin@x.com", "secret1")  # pehla = admin
    click(at, "🚪 Logout")
    # dusra user (student)
    st.cache_resource.clear()
    at.run()
    signup(at, "Student", "s@x.com", "secret2")
    assert at.session_state["user"]["role"] == "student"
    at.sidebar.radio[0].set_value("📚 Knowledge Base").run()
    assert any("sirf admin" in i.value for i in at.info)
