# 🎓 CampusMind: College AI Chatbot + Assistant

Ek full-stack Python project: **Streamlit frontend + SQLite + OpenRouter LLM**.

## Features
| # | Feature | File |
|---|---|---|
| 1 | Login / Sign up (bcrypt hashed passwords, pehla user = admin) | `auth.py`, `db.py` |
| 2b | **My Document mode**: apna PDF/TXT/MD upload karo (sirf aapko dikhta hai) aur us par chat karo | `app.py`, `rag.py`, `llm.py` |
| 2a | **General mode**: normal chat (padhai, coding, writing, kuch bhi), bina RAG/tools ke | `llm.py` |
| 2 | **Chatbot mode**: college documents pe **RAG**, jawab ke saath sources | `rag.py`, `llm.py` |
| 3 | **Assistant mode**: **tool calling** (LLM khud decide karta hai kaunsa tool chalana hai), aapke upload kiye document par bhi kaam karta hai | `tools.py`, `llm.py` |
| 4 | **Memory**: short-term (chat history) + long-term (facts database mein save) | `db.py`, `tools.py` |
| 5 | Knowledge Base page: PDF/TXT upload (admin), retrieval test | `app.py`, `rag.py` |
| 6 | Multiple chats per user, chat delete, chat export | `app.py` |
| 7 | Dashboard (usage stats + chart) aur About page | `app.py` |

**Tools:** `search_college_documents`, `search_my_documents`, `calculate_fees`, `get_college_notices`, `calculator`, `get_current_datetime`, `remember_fact`, `recall_memories`.

## Setup (Linux / Mac / Windows)
```bash
cd campusmind
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env            # Windows: copy .env.example .env
```
`.env` file kholke apni **nayi** OpenRouter key daalo:
```
OPENROUTER_API_KEY=your_new_key_here
```
Chalao:
```bash
streamlit run app.py
```
Browser mein `http://localhost:8501` khulega. Pehla signup karne wala **admin** banega.

Tests chalane ke liye (internet/API key ki zarurat nahi): `python -m pytest tests -q`

## Apne college ka data kaise daalein
1. Admin se login karo, **Knowledge Base** page kholo.
2. Apne college ke PDFs upload karo (fees, syllabus, rules). Sample document delete kar do.
3. `data/fees.json` aur `data/notices.json` mein apne college ke fees aur notices daalo (ye abhi **sample data** hai).
4. `.env` mein `COLLEGE_NAME=Your College` set karo.

## Architecture
```
User ──► Streamlit UI (app.py) ──► llm.py ──┬─ General mode ──► LLM (normal chat)
                                            ├─ My Document mode ─► rag.py (user ke private docs) ──► LLM
                                            ├─ Chatbot mode ──► rag.py (retrieve top chunks) ──► LLM
                                            └─ Assistant mode ─► LLM ⇄ tools.py (tool-calling loop)
                         db.py (SQLite): users · conversations · messages · memories · documents · chunks
```
**RAG flow:** document → chunks (700 chars, 120 overlap) → TF-IDF index → sawal aane pe top-4 chunks → LLM ko context ke roop mein → jawab + sources.
**Tool calling flow:** LLM ko tools ki list milti hai → wo `tool_calls` return karta hai → `run_tool()` function chalata hai → result wapas LLM ko → final jawab (max 4 rounds).
**Memory:** `remember_fact` tool user ke facts `memories` table mein save karta hai, aur har nayi chat ke system prompt mein inject hote hain.

## Demo script (college presentation, ~5 min)
1. **Sign up** karo (admin ban jaoge). Dikhao ki password hashed hai (database mein).
2. **Chatbot mode:** "What documents are needed for admission?" → jawab + **Sources** expander kholke dikhao.
3. Ek unrelated sawal: "Who won the cricket world cup?" → ab Chatbot mode college ke bahar ka sawal normal jawab deta hai, lekin college ke fees/dates documents mein na ho to andaza nahi lagata ("college office se puchho").
4. **Assistant mode:** "Calculate total fee for MCA with hostel" → **Tools used** expander mein `calculate_fees` dikhao.
5. "My name is Rahul, I study BCA 2nd year, remember it" → **Memory** page pe jaake saved fact dikhao. Naya chat kholo aur "What do you know about me?" pucho.
6. **Knowledge Base** page: ek PDF upload karo, "Test retrieval" mein chunks aur score dikhao.
7. **Dashboard** aur **About** page (architecture).

## Viva ke liye taiyari
- **RAG kya hai?** LLM ko jawab dene se pehle documents se relevant passages nikaal ke dena, taaki jawab apne data pe based ho.
- **Chatbot vs Assistant?** Chatbot = ek domain, documents se jawab. Assistant = tools, memory aur general help.
- **Tool calling kaise kaam karti hai?** LLM tools ke schema dekhta hai, decide karta hai kaunsa chalana hai aur arguments deta hai. Hamara code tool chalata hai aur result wapas bhejta hai.
- **TF-IDF kyun, embeddings kyun nahi?** Halka hai, koi model download nahi hota. Limitation: sirf keyword matching, meaning samajhna kamzor. Future: embeddings + vector DB.
- **Passwords safe kaise hain?** bcrypt hash + salt, plain text kabhi save nahi hota.
- **Memory kaise hai?** Short-term: chat history (last 20 messages). Long-term: database mein facts.

## Limitations aur Future scope
- Scanned PDF (image) ka text nahi nikalta (OCR chahiye).
- TF-IDF retrieval keyword based hai, embeddings se behtar hoga.
- Free model kabhi slow ya rate-limited ho sakta hai. `.env` mein `OPENROUTER_MODEL` badal sakte ho.
- Future: Hindi voice input, LangGraph multi-agent, Docker deployment, email verification.

## Troubleshooting
- **"API key nahi mili"**: `.env` file project folder mein honi chahiye aur key sahi honi chahiye.
- **Error 401/402/429**: key galat hai, credits khatam hain ya free model ka limit lag gaya. Kuch der baad try karo ya `OPENROUTER_MODEL` badlo.
- **Pehle se bana account/data reset karna ho**: app band karke `campusmind.db` file delete kar do.
# collage_project-
