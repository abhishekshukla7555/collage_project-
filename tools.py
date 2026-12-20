"""Tools jo AI assistant call kar sakta hai (function / tool calling).

Har tool ke 2 hisse hain:
  1) TOOL_SCHEMAS mein uska description (model ko batata hai ki tool kya karta hai)
  2) ek Python function jo asli kaam karta hai
run_tool() naam dekh ke sahi function chala deta hai aur result JSON string mein deta hai.
"""
import ast
import json
import operator
from datetime import datetime

import config
import db
import rag

# ---------------------------------------------------------------- schemas
TOOL_SCHEMAS = [
    {
        "type": "function",
        "function": {
            "name": "search_college_documents",
            "description": "Search the college knowledge base (admission, rules, hostel, placements, syllabus etc.) and return relevant passages with sources.",
            "parameters": {
                "type": "object",
                "properties": {"query": {"type": "string", "description": "What to search for"}},
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "search_my_documents",
            "description": "Read or search the documents the student uploaded themselves (their own PDF/TXT/notes). Use it whenever the student mentions 'my document', 'my file', 'my PDF', 'my notes', 'the document I uploaded', or asks to summarize, explain, extract points from, or quiz them on their upload. For a short document the complete text is returned.",
            "parameters": {
                "type": "object",
                "properties": {"query": {"type": "string", "description": "What to look for in the document, e.g. 'summary' or 'deadlines'"}},
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "calculate_fees",
            "description": "Calculate the total fee for a course. Use this for any fee total, per-year or full-course cost question.",
            "parameters": {
                "type": "object",
                "properties": {
                    "course": {"type": "string", "description": "Course name, e.g. BCA, MCA, BTECH CSE, MBA"},
                    "years": {"type": "integer", "description": "Number of years. Omit for the full course duration."},
                    "hostel": {"type": "boolean", "description": "Include hostel fee"},
                    "bus": {"type": "boolean", "description": "Include bus fee"},
                },
                "required": ["course"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_college_notices",
            "description": "Get the latest college notices and announcements, optionally filtered by a keyword.",
            "parameters": {
                "type": "object",
                "properties": {
                    "keyword": {"type": "string", "description": "Optional keyword filter"},
                    "limit": {"type": "integer", "description": "How many notices, default 5"},
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "calculator",
            "description": "Evaluate a math expression such as (55000*3)+4500. Supports + - * / ** % and parentheses.",
            "parameters": {
                "type": "object",
                "properties": {"expression": {"type": "string"}},
                "required": ["expression"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_current_datetime",
            "description": "Get the current date, day and time in India (IST).",
            "parameters": {"type": "object", "properties": {}},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "remember_fact",
            "description": "Save a lasting fact about the user (name, course, semester, interests, goals) so it is remembered in future chats. Use only when the user shares something worth remembering.",
            "parameters": {
                "type": "object",
                "properties": {"fact": {"type": "string", "description": "Short fact, e.g. 'Studies BCA 2nd year'"}},
                "required": ["fact"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "recall_memories",
            "description": "List everything saved in long-term memory about the user.",
            "parameters": {"type": "object", "properties": {}},
        },
    },
]


# ---------------------------------------------------------------- tool functions
def search_college_documents(query: str, **_):
    results = rag.search(query)
    if not results:
        return {"found": False, "message": "No relevant information found in the knowledge base."}
    return {
        "found": True,
        "results": [
            {"text": r["text"], "source": r["source"], "page": r["page"]} for r in results
        ],
    }


def search_my_documents(query: str = "", user_id=None, doc_id=None, **_):
    """User ke apne (private) uploaded documents se context. Dusre user ke documents kabhi nahi."""
    if not user_id:
        return {"found": False, "message": "No user."}
    ctx = rag.personal_context(user_id, query or "", doc_id)
    if not ctx["has_docs"]:
        return {
            "found": False,
            "message": "The student has not uploaded any document yet. Ask them to upload one in the 'My documents' panel.",
        }
    return {
        "found": True,
        "complete_document": ctx["full"],
        "results": [{"text": r["text"], "source": r["source"], "page": r["page"]} for r in ctx["results"]],
    }


def _load_fees():
    return json.loads((config.DATA_DIR / "fees.json").read_text(encoding="utf-8"))


def calculate_fees(course: str, years=None, hostel=False, bus=False, **_):
    data = _load_fees()
    courses = {k.upper(): v for k, v in data["courses"].items()}
    key = course.strip().upper().replace(".", "").replace("-", " ")
    key = " ".join(key.split())
    if key not in courses:
        # B.Tech CSE / btech cse jaise variants ko match karne ki koshish
        compact = key.replace(" ", "")
        match = [k for k in courses if k.replace(" ", "") == compact]
        if not match:
            return {"error": f"Course '{course}' not found.", "available_courses": sorted(courses)}
        key = match[0]
    info = courses[key]
    n = int(years) if years else info["duration_years"]
    n = max(1, min(n, info["duration_years"]))
    tuition = info["tuition_per_year"] * n
    exam = info["exam_fee_per_year"] * n
    hostel_fee = data["hostel_per_year"] * n if hostel else 0
    bus_fee = data["bus_per_year"] * n if bus else 0
    total = tuition + exam + hostel_fee + bus_fee
    return {
        "course": key,
        "years": n,
        "currency": data["currency"],
        "tuition": tuition,
        "exam_fee": exam,
        "hostel_fee": hostel_fee,
        "bus_fee": bus_fee,
        "total": total,
    }


def get_college_notices(keyword=None, limit=5, **_):
    notices = json.loads((config.DATA_DIR / "notices.json").read_text(encoding="utf-8"))
    notices.sort(key=lambda n: n["date"], reverse=True)
    if keyword:
        kw = keyword.lower()
        notices = [n for n in notices if kw in n["title"].lower() or kw in n["body"].lower()]
    return {"count": len(notices[: int(limit or 5)]), "notices": notices[: int(limit or 5)]}


_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Pow: operator.pow,
    ast.Mod: operator.mod,
    ast.USub: operator.neg,
    ast.UAdd: operator.pos,
}


def _eval_node(node):
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return node.value
    if isinstance(node, ast.BinOp) and type(node.op) in _OPS:
        left, right = _eval_node(node.left), _eval_node(node.right)
        if isinstance(node.op, ast.Pow) and abs(right) > 100:
            raise ValueError("Exponent too large")
        return _OPS[type(node.op)](left, right)
    if isinstance(node, ast.UnaryOp) and type(node.op) in _OPS:
        return _OPS[type(node.op)](_eval_node(node.operand))
    raise ValueError("Only numbers and + - * / ** % are allowed")


def calculator(expression: str, **_):
    """Safe calculator: eval() nahi, sirf ast se numbers aur operators."""
    try:
        tree = ast.parse(expression.replace(",", "").strip(), mode="eval")
        return {"expression": expression, "result": _eval_node(tree.body)}
    except ZeroDivisionError:
        return {"error": "Division by zero"}
    except (ValueError, SyntaxError) as e:
        return {"error": f"Invalid expression: {e}"}


def get_current_datetime(**_):
    try:
        from zoneinfo import ZoneInfo

        now = datetime.now(ZoneInfo("Asia/Kolkata"))
    except Exception:
        now = datetime.now()
    return {"date": now.strftime("%d %B %Y"), "day": now.strftime("%A"), "time": now.strftime("%I:%M %p")}


def remember_fact(fact: str, user_id=None, **_):
    if not user_id:
        return {"error": "No user"}
    if not fact or len(fact.strip()) < 3:
        return {"error": "Fact too short"}
    db.add_memory(user_id, fact[:300])
    return {"saved": fact[:300]}


def recall_memories(user_id=None, **_):
    if not user_id:
        return {"memories": []}
    return {"memories": [m["fact"] for m in db.list_memories(user_id)]}


REGISTRY = {
    "search_college_documents": search_college_documents,
    "search_my_documents": search_my_documents,
    "calculate_fees": calculate_fees,
    "get_college_notices": get_college_notices,
    "calculator": calculator,
    "get_current_datetime": get_current_datetime,
    "remember_fact": remember_fact,
    "recall_memories": recall_memories,
}


def run_tool(name: str, arguments, user_id=None, doc_id=None) -> str:
    """Tool chalao. arguments dict ya JSON string ho sakta hai. Hamesha JSON string return karta hai."""
    if isinstance(arguments, str):
        try:
            arguments = json.loads(arguments or "{}")
        except ValueError:
            return json.dumps({"error": "Invalid tool arguments"})
    arguments = dict(arguments or {})
    arguments.pop("user_id", None)  # model apna user_id nahi bhej sakta (security)
    arguments.pop("doc_id", None)
    func = REGISTRY.get(name)
    if func is None:
        return json.dumps({"error": f"Unknown tool: {name}"})
    try:
        return json.dumps(func(user_id=user_id, doc_id=doc_id, **arguments), ensure_ascii=False)
    except TypeError as e:
        return json.dumps({"error": f"Bad arguments: {e}"})
    except Exception as e:  # tool ke error se pura app crash na ho
        return json.dumps({"error": f"Tool failed: {e}"})
