"""Core logic ke tests. LLM ki jagah ek fake client use hota hai, to internet/API key nahi chahiye."""
import json
from types import SimpleNamespace

import auth
import config
import db
import llm
import rag
import tools


# ----------------------------------------------------------- fake LLM client
def make_msg(content=None, tool_calls=None):
    return SimpleNamespace(content=content, tool_calls=tool_calls)


def make_call(call_id, name, args):
    return SimpleNamespace(
        id=call_id, function=SimpleNamespace(name=name, arguments=json.dumps(args))
    )


class FakeClient:
    """Pehle se likhe hue replies ek-ek karke deta hai."""

    def __init__(self, script):
        self.script = list(script)
        self.calls = []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def _create(self, **kwargs):
        self.calls.append(kwargs)
        item = self.script.pop(0)
        if isinstance(item, Exception):
            raise item
        return SimpleNamespace(choices=[SimpleNamespace(message=item)])


# ----------------------------------------------------------- auth
def test_signup_login_and_roles(fresh_db):
    ok, _, first = auth.signup("Abhishek", "A@Example.com", "secret1")
    assert ok and first["role"] == "admin"
    ok, _, second = auth.signup("Rahul", "rahul@example.com", "secret2")
    assert ok and second["role"] == "student"

    assert auth.login("a@example.com", "secret1")[0] is True
    assert auth.login("a@example.com", "wrong")[0] is False
    assert auth.login("nobody@example.com", "secret1")[0] is False


def test_signup_validation(fresh_db):
    assert auth.signup("A", "a@b.com", "secret1")[0] is False  # naam chhota
    assert auth.signup("Abc", "not-an-email", "secret1")[0] is False
    assert auth.signup("Abc", "a@b.com", "123")[0] is False  # password chhota
    assert auth.signup("Abc", "a@b.com", "secret1")[0] is True
    assert auth.signup("Abc", "A@B.com", "secret1")[0] is False  # duplicate email


def test_password_is_hashed(fresh_db):
    _, _, user = auth.signup("Abc", "a@b.com", "secret1")
    assert user["password_hash"] != "secret1"
    assert auth.verify_password("secret1", user["password_hash"])


# ----------------------------------------------------------- rag
def test_chunk_text_overlap_and_limits():
    text = " ".join(f"word{i}" for i in range(600))
    chunks = rag.chunk_text(text, size=300, overlap=50)
    assert len(chunks) > 1
    assert all(len(c) <= 310 for c in chunks)
    assert rag.chunk_text("   ") == []


def test_rag_finds_right_chunk(fresh_db):
    rag.seed_sample_data()
    hits = rag.search("What is the hostel fee?")
    assert hits and "hostel" in hits[0]["text"].lower()
    assert hits[0]["source"] == "sample_college_info.txt"

    hits = rag.search("minimum attendance for exams")
    assert any("75 percent" in h["text"] for h in hits)

    assert rag.search("quantum chromodynamics lattice") == []


def test_rag_ingest_txt_and_delete(fresh_db):
    n = rag.ingest("rules.txt", b"Library fine is Rs 5 per day for late books. " * 30)
    assert n >= 1
    assert any(d["filename"] == "rules.txt" for d in db.list_documents())
    assert rag.search("library fine")
    doc_id = db.list_documents()[0]["id"]
    db.delete_document(doc_id)
    assert rag.search("library fine") == []


def test_rag_rejects_bad_file(fresh_db):
    try:
        rag.ingest("photo.png", b"x")
        assert False, "should raise"
    except ValueError:
        pass


# ----------------------------------------------------------- tools
def test_fee_calculator(fresh_db):
    r = tools.calculate_fees("BCA")
    assert r["total"] == 55000 * 3 + 3000 * 3
    r = tools.calculate_fees("bca", hostel=True)
    assert r["total"] == 174000 + 70000 * 3
    r = tools.calculate_fees("B.Tech CSE", years=1, bus=True)
    assert r["total"] == 120000 + 5000 + 18000
    assert "error" in tools.calculate_fees("Pharmacy")


def test_calculator_is_safe():
    assert tools.calculator("(55000*3)+4500")["result"] == 169500
    assert tools.calculator("10/4")["result"] == 2.5
    assert "error" in tools.calculator("__import__('os').system('echo hi')")
    assert "error" in tools.calculator("9**9**9")
    assert "error" in tools.calculator("1/0")


def test_notices_and_datetime():
    assert tools.get_college_notices(limit=2)["count"] == 2
    assert tools.get_college_notices(keyword="placement")["count"] >= 1
    assert {"date", "day", "time"} <= set(tools.get_current_datetime())


def test_memory_tools(fresh_db):
    _, _, user = auth.signup("Abc", "a@b.com", "secret1")
    out = json.loads(tools.run_tool("remember_fact", {"fact": "Studies MCA"}, user_id=user["id"]))
    assert out["saved"] == "Studies MCA"
    tools.run_tool("remember_fact", '{"fact": "studies mca"}', user_id=user["id"])  # duplicate
    mems = json.loads(tools.run_tool("recall_memories", {}, user_id=user["id"]))["memories"]
    assert mems == ["Studies MCA"]


def test_run_tool_handles_bad_input():
    assert "error" in json.loads(tools.run_tool("nope", {}))
    assert "error" in json.loads(tools.run_tool("calculator", "{bad json"))
    assert "error" in json.loads(tools.run_tool("calculator", {"wrong_arg": 1}))


# ----------------------------------------------------------- llm modes
def _user(fresh_db):
    _, _, user = auth.signup("Abhishek", "a@b.com", "secret1")
    return user


def test_chatbot_mode_uses_rag_and_returns_sources(fresh_db):
    rag.seed_sample_data()
    user = _user(fresh_db)
    client = FakeClient([make_msg("Hostel fee is Rs 70,000 per year.")])
    out = llm.generate_reply(
        "Chatbot", [{"role": "user", "content": "What is the hostel fee?"}], user, client
    )
    assert out["reply"].startswith("Hostel fee")
    assert out["sources"] and out["sources"][0]["source"] == "sample_college_info.txt"
    system = client.calls[0]["messages"][0]["content"]
    assert "70,000" in system and "CONTEXT" in system
    assert "tools" not in client.calls[0]  # chatbot mode mein tools nahi


def test_chatbot_mode_with_no_context(fresh_db):
    user = _user(fresh_db)
    client = FakeClient([make_msg("I don't have that information.")])
    out = llm.generate_reply(
        "Chatbot", [{"role": "user", "content": "Who won the cricket world cup?"}], user, client
    )
    assert out["sources"] == []
    assert "No relevant information" in client.calls[0]["messages"][0]["content"]


def test_general_mode_is_normal_chat(fresh_db):
    rag.seed_sample_data()
    user = _user(fresh_db)
    client = FakeClient([make_msg("Cricket World Cup details...")])
    out = llm.generate_reply(
        "General", [{"role": "user", "content": "Who won the cricket world cup?"}], user, client
    )
    assert out["reply"].startswith("Cricket")
    assert out["sources"] == [] and out["tools"] == []
    assert "tools" not in client.calls[0]  # general mode mein tools nahi
    system = client.calls[0]["messages"][0]["content"]
    assert "CONTEXT" not in system  # RAG context nahi


def test_assistant_mode_tool_calling_loop(fresh_db):
    user = _user(fresh_db)
    client = FakeClient(
        [
            make_msg(None, [make_call("c1", "calculate_fees", {"course": "MCA", "hostel": True})]),
            make_msg("MCA total with hostel is Rs 4,06,000."),
        ]
    )
    out = llm.generate_reply(
        "Assistant", [{"role": "user", "content": "MCA total fee with hostel?"}], user, client
    )
    assert out["reply"].startswith("MCA total")
    assert [t["name"] for t in out["tools"]] == ["calculate_fees"]
    # tool ka result model ko wapas gaya?
    second_call_msgs = client.calls[1]["messages"]
    assert second_call_msgs[-1]["role"] == "tool"
    assert json.loads(second_call_msgs[-1]["content"])["total"] == (85000 + 4000) * 2 + 70000 * 2
    assert client.calls[0]["tools"]  # tools bheje gaye


def test_assistant_search_tool_adds_sources_and_memory_injected(fresh_db):
    rag.seed_sample_data()
    user = _user(fresh_db)
    db.add_memory(user["id"], "Studies BCA 2nd year")
    client = FakeClient(
        [
            make_msg(None, [make_call("c1", "search_college_documents", {"query": "attendance rule"})]),
            make_msg("You need 75% attendance."),
        ]
    )
    out = llm.generate_reply(
        "Assistant", [{"role": "user", "content": "attendance rule?"}], user, client
    )
    assert out["sources"], "search tool ke sources return hone chahiye"
    assert "Studies BCA 2nd year" in client.calls[0]["messages"][0]["content"]


def test_assistant_remember_fact_saves_to_db(fresh_db):
    user = _user(fresh_db)
    client = FakeClient(
        [
            make_msg(None, [make_call("c1", "remember_fact", {"fact": "Name is Abhishek, MCA"})]),
            make_msg("Got it!"),
        ]
    )
    llm.generate_reply("Assistant", [{"role": "user", "content": "I am in MCA"}], user, client)
    assert [m["fact"] for m in db.list_memories(user["id"])] == ["Name is Abhishek, MCA"]


def test_assistant_falls_back_when_model_has_no_tool_support(fresh_db):
    user = _user(fresh_db)
    client = FakeClient([RuntimeError("tools not supported"), make_msg("Plain answer")])
    out = llm.generate_reply("Assistant", [{"role": "user", "content": "hi"}], user, client)
    assert out["reply"] == "Plain answer" and not out.get("error")


def test_tool_round_limit_ends_with_final_answer(fresh_db, monkeypatch):
    user = _user(fresh_db)
    monkeypatch.setattr(config, "MAX_TOOL_ROUNDS", 2)
    loop = make_msg(None, [make_call("c", "get_current_datetime", {})])
    client = FakeClient([loop, loop, make_msg("Done after limit")])
    out = llm.generate_reply("Assistant", [{"role": "user", "content": "time?"}], user, client)
    assert out["reply"] == "Done after limit"
    assert "tools" not in client.calls[-1]


def test_llm_errors_become_friendly_message(fresh_db):
    user = _user(fresh_db)
    client = FakeClient([RuntimeError("boom"), RuntimeError("boom")])
    out = llm.generate_reply("Assistant", [{"role": "user", "content": "hi"}], user, client)
    assert out["error"] and "boom" in out["reply"]


def test_missing_api_key_message(fresh_db, monkeypatch):
    user = _user(fresh_db)
    monkeypatch.setattr(config, "OPENROUTER_API_KEY", "")
    out = llm.generate_reply("Chatbot", [{"role": "user", "content": "hi"}], user)
    assert out["error"] and "API key" in out["reply"]


# ----------------------------------------------------------- chats in db
def test_conversations_are_private_per_user(fresh_db):
    _, _, u1 = auth.signup("One", "one@x.com", "secret1")
    _, _, u2 = auth.signup("Two", "two@x.com", "secret2")
    cid = db.create_conversation(u1["id"], "hello")
    db.add_message(cid, "user", "hi", {"a": 1})
    assert db.get_messages(cid)[0]["meta"] == {"a": 1}
    assert db.conversation_belongs_to(cid, u1["id"])
    assert not db.conversation_belongs_to(cid, u2["id"])
    db.delete_conversation(cid, u2["id"])  # dusra user delete nahi kar sakta
    assert db.list_conversations(u1["id"])
    db.delete_conversation(cid, u1["id"])
    assert db.list_conversations(u1["id"]) == [] and db.get_messages(cid) == []


# ----------------------------------------------------------- my document (personal RAG)
def _two_users(fresh_db):
    _, _, u1 = auth.signup("Rahul", "r@b.com", "secret1")
    _, _, u2 = auth.signup("Priya", "p@b.com", "secret1")
    return u1, u2


def test_personal_docs_are_private_and_not_in_college_kb(fresh_db):
    u1, u2 = _two_users(fresh_db)
    rag.ingest("my_notes.txt", b"Quantum zebra project deadline is 5 March.", u1["id"], private=True)
    # u1 ko dikhta hai
    assert [d["filename"] for d in db.list_documents(user_id=u1["id"])] == ["my_notes.txt"]
    # u2 ko nahi dikhta, aur college (shared) list/search me bhi nahi
    assert db.list_documents(user_id=u2["id"]) == []
    assert db.list_documents() == []
    assert rag.search("quantum zebra deadline") == []
    assert rag.personal_context(u2["id"], "quantum zebra")["has_docs"] is False


def test_personal_delete_only_own_document(fresh_db):
    u1, u2 = _two_users(fresh_db)
    rag.ingest("a.txt", b"hello world document text", u1["id"], private=True)
    doc_id = db.list_documents(user_id=u1["id"])[0]["id"]
    db.delete_document(doc_id, u2["id"])          # doosra user delete nahi kar sakta
    assert len(db.list_documents(user_id=u1["id"])) == 1
    db.delete_document(doc_id)                    # admin ka shared-delete private ko nahi chhoota
    assert len(db.list_documents(user_id=u1["id"])) == 1
    db.delete_document(doc_id, u1["id"])
    assert db.list_documents(user_id=u1["id"]) == []


def test_my_document_mode_small_doc_sends_full_text(fresh_db):
    u1, _ = _two_users(fresh_db)
    rag.ingest("notes.txt", b"Project deadline is 5 March. Viva is on 9 March.", u1["id"], private=True)
    client = FakeClient([make_msg("Deadline 5 March.")])
    out = llm.generate_reply(
        "My Document", [{"role": "user", "content": "Summarize this document"}], u1, client
    )
    system = client.calls[0]["messages"][0]["content"]
    assert "5 March" in system and "9 March" in system and "complete document" in system
    assert "tools" not in client.calls[0]
    assert out["reply"] == "Deadline 5 March."


def test_my_document_mode_large_doc_uses_retrieval(fresh_db, monkeypatch):
    u1, _ = _two_users(fresh_db)
    monkeypatch.setattr(config, "DOC_FULL_CONTEXT_CHARS", 200)
    text = "\n\n".join(
        [f"Section {i}: filler paragraph about unrelated subject number {i}. " * 6 for i in range(30)]
        + ["The special laboratory password rotation happens every Thursday evening."]
    )
    rag.ingest("big.txt", text.encode(), u1["id"], private=True)
    client = FakeClient([make_msg("Every Thursday.")])
    out = llm.generate_reply(
        "My Document",
        [{"role": "user", "content": "When does the laboratory password rotation happen?"}],
        u1,
        client,
    )
    system = client.calls[0]["messages"][0]["content"]
    assert "Thursday" in system and "most relevant parts" in system
    assert out["sources"] and out["sources"][0]["source"] == "big.txt"


def test_my_document_mode_without_docs_asks_to_upload(fresh_db):
    u1, _ = _two_users(fresh_db)
    client = FakeClient([])  # LLM call nahi hona chahiye
    out = llm.generate_reply("My Document", [{"role": "user", "content": "hi"}], u1, client)
    assert "upload" in out["reply"].lower() and client.calls == []


def test_my_document_mode_specific_doc_only(fresh_db):
    u1, _ = _two_users(fresh_db)
    rag.ingest("one.txt", b"Alpha document talks about apples.", u1["id"], private=True)
    rag.ingest("two.txt", b"Beta document talks about bananas.", u1["id"], private=True)
    two_id = [d["id"] for d in db.list_documents(user_id=u1["id"]) if d["filename"] == "two.txt"][0]
    client = FakeClient([make_msg("ok")])
    llm.generate_reply(
        "My Document", [{"role": "user", "content": "what is this about"}], u1, client, doc_id=two_id
    )
    system = client.calls[0]["messages"][0]["content"]
    assert "bananas" in system and "apples" not in system


def test_old_database_gets_is_private_column(tmp_path, monkeypatch):
    import sqlite3

    path = str(tmp_path / "old.db")
    con = sqlite3.connect(path)
    con.executescript(
        """CREATE TABLE documents(id INTEGER PRIMARY KEY AUTOINCREMENT, filename TEXT NOT NULL,
           uploaded_by INTEGER, created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP);
           INSERT INTO documents(filename) VALUES('old.txt');"""
    )
    con.commit()
    con.close()
    monkeypatch.setattr(config, "DB_PATH", path)
    db.init_db()
    assert [d["filename"] for d in db.list_documents()] == ["old.txt"]  # purana doc shared hi rahe


# ----------------------------------------------------------- chatbot hybrid + assistant on my document
def test_chatbot_prompt_allows_general_questions(fresh_db):
    user = _user(fresh_db)
    client = FakeClient([make_msg("Argentina won.")])
    llm.generate_reply("Chatbot", [{"role": "user", "content": "Who won the world cup?"}], user, client)
    system = client.calls[0]["messages"][0]["content"]
    assert "NOT about the college" in system and "own knowledge" in system
    assert "Never invent college fees" in system  # college facts abhi bhi strict


def test_search_my_documents_tool_is_private(fresh_db):
    u1, u2 = _two_users(fresh_db)
    rag.ingest("mine.txt", b"Secret lab report: sample B showed 42 percent yield.", u1["id"], private=True)
    mine = json.loads(tools.run_tool("search_my_documents", {"query": "yield"}, user_id=u1["id"]))
    assert mine["found"] and mine["complete_document"] and "42 percent" in mine["results"][0]["text"]
    other = json.loads(tools.run_tool("search_my_documents", {"query": "yield"}, user_id=u2["id"]))
    assert other["found"] is False
    # model apna user_id/doc_id bhej ke dusre ka document nahi padh sakta
    spoof = json.loads(
        tools.run_tool("search_my_documents", {"query": "yield", "user_id": u1["id"]}, user_id=u2["id"])
    )
    assert spoof["found"] is False


def test_assistant_can_use_my_document_tool(fresh_db):
    u1, _ = _two_users(fresh_db)
    rag.ingest("notes.txt", b"Assignment 3 is due on 12 April. Viva on 20 April.", u1["id"], private=True)
    client = FakeClient(
        [
            make_msg(None, [make_call("c1", "search_my_documents", {"query": "summary"})]),
            make_msg("Assignment 3 due 12 April."),
        ]
    )
    out = llm.generate_reply(
        "Assistant", [{"role": "user", "content": "Summarize my uploaded document"}], u1, client
    )
    assert out["reply"].startswith("Assignment 3")
    assert out["tools"][0]["name"] == "search_my_documents"
    system = client.calls[0]["messages"][0]["content"]
    assert "notes.txt" in system  # model ko pata hai ki doc uploaded hai
    tool_msg = [m for m in client.calls[1]["messages"] if m["role"] == "tool"][0]
    assert "12 April" in tool_msg["content"]
