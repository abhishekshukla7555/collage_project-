"""OpenRouter se baat karna: Chatbot mode (RAG) aur Assistant mode (tool calling + memory)."""
import json

from openai import OpenAI

import config
import db
import rag
import tools

CHATBOT_PROMPT = """You are CampusMind, the friendly helpdesk chatbot of {college}.
Below is CONTEXT taken from the college documents. Follow these rules:
1. If the question is about the college (fees, admission, rules, dates, hostel, placements, syllabus, timings, etc.): answer ONLY from the CONTEXT. If the CONTEXT does not have it, say you do not have that specific college information and suggest contacting the college office. Never invent college fees, dates, rules or numbers.
2. If the question is NOT about the college (greetings, general knowledge, studies, coding, writing, everyday doubts): answer normally and helpfully from your own knowledge. Do not tell the student to contact the college office for these.
Reply in the same language style the student uses (English, Hindi or Hinglish). Keep answers short and clear.

CONTEXT:
{context}
"""

GENERAL_PROMPT = """You are CampusMind, a friendly and knowledgeable AI chat assistant for students of {college}.
Have a normal conversation: answer general questions, help with studies, coding, writing, career advice and everyday doubts.
You do NOT have access to the college documents in this mode, so never state specific college fees, dates or rules as facts. If asked about them, suggest switching to Chatbot mode (documents) or Assistant mode (tools).
Reply in the same language style the student uses (English, Hindi or Hinglish). Be clear, helpful and concise.
"""

DOCUMENT_PROMPT = """You are CampusMind, helping a student of {college} chat with the document(s) they uploaded.
Answer using ONLY the DOCUMENT CONTENT below. {scope_note}
If the answer is not in the content, say clearly that the document does not mention it (do not guess). You may summarize, explain, list key points, or answer questions about it.
Mention the page number when it helps, like (p.3).
Reply in the same language style the student uses (English, Hindi or Hinglish). Be clear and well organised.

DOCUMENT CONTENT:
{context}
"""

NO_DOCS_REPLY = (
    "📎 Abhi aapne koi document upload nahi kiya hai. Upar **My documents** expander mein "
    "PDF/TXT/MD file upload karo, phir us par sawal pucho (jaise: *Summarize this document*)."
)

ASSISTANT_PROMPT = """You are CampusMind, a smart AI assistant for students of {college}.
You can use tools. Rules:
- For any college fact (admission, rules, hostel, placements, syllabus, timings) call search_college_documents first. Never guess college facts.
- For fee totals call calculate_fees. For other math call calculator.
- For latest announcements call get_college_notices. For today's date or time call get_current_datetime.
- When the student shares something lasting about themselves (name, course, semester, goals), call remember_fact.
- When the student mentions their own uploaded document, file, PDF or notes (or asks to summarize, explain, find points in, or quiz them on it), call search_my_documents and answer from it, mentioning page numbers. If it says nothing is uploaded, ask them to upload a file in the "My documents" panel.
- For general study help, coding doubts and writing, answer directly without tools.
Reply in the same language style the student uses (English, Hindi or Hinglish). Be clear and friendly.
"""


def get_client():
    return OpenAI(base_url=config.OPENROUTER_BASE_URL, api_key=config.OPENROUTER_API_KEY)


def _memory_block(user) -> str:
    facts = [m["fact"] for m in db.list_memories(user["id"])]
    if not facts:
        return f"\nStudent name: {user['name']}."
    lines = "\n".join(f"- {f}" for f in facts)
    return f"\nStudent name: {user['name']}.\nWhat you remember about this student:\n{lines}"


def _docs_block(user) -> str:
    docs = db.list_documents(user_id=user["id"])
    if not docs:
        return ""
    names = ", ".join(d["filename"] for d in docs)
    return f"\nThe student has uploaded these personal documents (use search_my_documents to read them): {names}."


def _trim(history):
    msgs = [{"role": m["role"], "content": m["content"]} for m in history if m["role"] in ("user", "assistant")]
    return msgs[-config.HISTORY_MESSAGES:]


def _complete(client, messages, with_tools=False):
    kwargs = {"model": config.MODEL, "messages": messages}
    if with_tools:
        kwargs["tools"] = tools.TOOL_SCHEMAS
        kwargs["tool_choice"] = "auto"
    return client.chat.completions.create(**kwargs).choices[0].message


def _snippet(text, n=260):
    text = " ".join(text.split())
    return text if len(text) <= n else text[: n - 1] + "…"


# ---------------------------------------------------------------- general mode (normal chat)
def general_reply(history, user, client):
    system = GENERAL_PROMPT.format(college=config.COLLEGE_NAME) + _memory_block(user)
    msg = _complete(client, [{"role": "system", "content": system}] + _trim(history))
    return {"reply": msg.content or "", "sources": [], "tools": []}


# ---------------------------------------------------------------- my document mode (personal RAG)
def personal_reply(history, user, client, doc_id=None):
    ctx = rag.personal_context(user["id"], _rag_query(history), doc_id)
    if not ctx["has_docs"]:
        return {"reply": NO_DOCS_REPLY, "sources": [], "tools": []}
    found = ctx["results"]
    context = "\n\n".join(f"[{r['source']} p.{r['page']}]\n{r['text']}" for r in found)
    scope_note = (
        "You have the complete document."
        if ctx["full"]
        else "You only have the most relevant parts of a long document, so if something seems missing, say the shown parts do not cover it and ask the student to be more specific."
    )
    system = DOCUMENT_PROMPT.format(college=config.COLLEGE_NAME, scope_note=scope_note, context=context)
    system += _memory_block(user)
    msg = _complete(client, [{"role": "system", "content": system}] + _trim(history))
    sources = [] if ctx["full"] else [
        {"source": r["source"], "page": r["page"], "text": _snippet(r["text"])} for r in found
    ]
    return {"reply": msg.content or "", "sources": sources, "tools": []}


# ---------------------------------------------------------------- chatbot mode (RAG)
def _rag_query(history):
    users = [m["content"] for m in history if m["role"] == "user"]
    if not users:
        return ""
    query = users[-1]
    if len(query.split()) < 4 and len(users) > 1:  # chhota follow-up: pichla sawal bhi jodo
        query = users[-2] + " " + query
    return query


def chatbot_reply(history, user, client):
    found = rag.search(_rag_query(history))
    if found:
        context = "\n\n".join(f"[{r['source']} p.{r['page']}]\n{r['text']}" for r in found)
    else:
        context = "(No relevant information found in the knowledge base.)"
    system = CHATBOT_PROMPT.format(college=config.COLLEGE_NAME, context=context) + _memory_block(user)
    msg = _complete(client, [{"role": "system", "content": system}] + _trim(history))
    sources = [
        {"source": r["source"], "page": r["page"], "text": _snippet(r["text"])} for r in found
    ]
    return {"reply": msg.content or "", "sources": sources, "tools": []}


# ---------------------------------------------------------------- assistant mode (tool calling)
def assistant_reply(history, user, client, doc_id=None):
    system = ASSISTANT_PROMPT.format(college=config.COLLEGE_NAME) + _memory_block(user) + _docs_block(user)
    messages = [{"role": "system", "content": system}] + _trim(history)
    tool_events, sources = [], []

    for round_no in range(config.MAX_TOOL_ROUNDS):
        try:
            msg = _complete(client, messages, with_tools=True)
        except Exception:
            if round_no == 0:  # model tools support nahi karta: bina tools ke jawab do
                msg = _complete(client, messages)
                return {"reply": msg.content or "", "sources": [], "tools": []}
            raise

        calls = getattr(msg, "tool_calls", None)
        if not calls:
            return {"reply": msg.content or "", "sources": sources, "tools": tool_events}

        messages.append(
            {
                "role": "assistant",
                "content": msg.content or "",
                "tool_calls": [
                    {
                        "id": tc.id,
                        "type": "function",
                        "function": {"name": tc.function.name, "arguments": tc.function.arguments or "{}"},
                    }
                    for tc in calls
                ],
            }
        )
        for tc in calls:
            result = tools.run_tool(tc.function.name, tc.function.arguments, user_id=user["id"], doc_id=doc_id)
            messages.append({"role": "tool", "tool_call_id": tc.id, "content": result})
            tool_events.append(
                {"name": tc.function.name, "args": tc.function.arguments or "{}", "result": _snippet(result, 400)}
            )
            if tc.function.name in ("search_college_documents", "search_my_documents"):
                try:
                    data = json.loads(result)
                    if data.get("complete_document"):  # poora doc tha: sources list bharne ki zarurat nahi
                        continue
                    for r in data.get("results", []):
                        sources.append({"source": r["source"], "page": r["page"], "text": _snippet(r["text"])})
                except ValueError:
                    pass

    # Tool rounds ki limit khatam: ab bina tools ke final jawab
    msg = _complete(client, messages)
    return {"reply": msg.content or "", "sources": sources, "tools": tool_events}


# ---------------------------------------------------------------- entry point
def generate_reply(mode, history, user, client=None, doc_id=None):
    """mode = 'General' (normal chat), 'My Document' (apna document), 'Chatbot' (college RAG) ya 'Assistant' (tools). Error aaye to friendly message return karta hai."""
    if client is None:
        if not config.OPENROUTER_API_KEY:
            return {
                "reply": "⚠️ OpenRouter API key nahi mili. `.env` file mein `OPENROUTER_API_KEY=...` daalo aur app dobara chalao.",
                "sources": [],
                "tools": [],
                "error": True,
            }
        client = get_client()
    try:
        if mode == "My Document":
            return personal_reply(history, user, client, doc_id)
        if mode == "Assistant":
            return assistant_reply(history, user, client, doc_id)
        fn = {"General": general_reply, "Chatbot": chatbot_reply}.get(mode, assistant_reply)
        return fn(history, user, client)
    except Exception as e:
        return {"reply": f"⚠️ AI se jawab nahi mila: {e}", "sources": [], "tools": [], "error": True}
