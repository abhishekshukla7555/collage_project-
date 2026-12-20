"""SQLite database: users, conversations, messages, memories, documents, chunks."""
import json
import sqlite3
from contextlib import contextmanager

import config


@contextmanager
def get_conn():
    conn = sqlite3.connect(config.DB_PATH)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    try:
        yield conn
        conn.commit()
    finally:
        conn.close()


def init_db():
    with get_conn() as c:
        c.executescript(
            """
            CREATE TABLE IF NOT EXISTS users(
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                name TEXT NOT NULL,
                email TEXT NOT NULL UNIQUE,
                password_hash TEXT NOT NULL,
                role TEXT NOT NULL DEFAULT 'student',
                created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
            );
            CREATE TABLE IF NOT EXISTS conversations(
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
                title TEXT NOT NULL DEFAULT 'New chat',
                created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
            );
            CREATE TABLE IF NOT EXISTS messages(
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                conversation_id INTEGER NOT NULL REFERENCES conversations(id) ON DELETE CASCADE,
                role TEXT NOT NULL,
                content TEXT NOT NULL,
                meta TEXT NOT NULL DEFAULT '{}',
                created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
            );
            CREATE TABLE IF NOT EXISTS memories(
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
                fact TEXT NOT NULL,
                created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
            );
            CREATE TABLE IF NOT EXISTS documents(
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                filename TEXT NOT NULL,
                uploaded_by INTEGER REFERENCES users(id) ON DELETE SET NULL,
                is_private INTEGER NOT NULL DEFAULT 0,
                created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
            );
            CREATE TABLE IF NOT EXISTS chunks(
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                document_id INTEGER NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
                page INTEGER NOT NULL DEFAULT 1,
                text TEXT NOT NULL
            );
            """
        )
        # Purane database ke liye migration: is_private column
        cols = [r["name"] for r in c.execute("PRAGMA table_info(documents)")]
        if "is_private" not in cols:
            c.execute("ALTER TABLE documents ADD COLUMN is_private INTEGER NOT NULL DEFAULT 0")


# ---------------- users ----------------
def count_users() -> int:
    with get_conn() as c:
        return c.execute("SELECT COUNT(*) FROM users").fetchone()[0]


def create_user(name, email, password_hash, role="student") -> int:
    with get_conn() as c:
        cur = c.execute(
            "INSERT INTO users(name, email, password_hash, role) VALUES(?,?,?,?)",
            (name, email.lower(), password_hash, role),
        )
        return cur.lastrowid


def get_user_by_email(email):
    with get_conn() as c:
        row = c.execute("SELECT * FROM users WHERE email = ?", (email.lower(),)).fetchone()
        return dict(row) if row else None


# ---------------- conversations & messages ----------------
def create_conversation(user_id, title="New chat") -> int:
    with get_conn() as c:
        return c.execute(
            "INSERT INTO conversations(user_id, title) VALUES(?,?)", (user_id, title)
        ).lastrowid


def list_conversations(user_id):
    with get_conn() as c:
        rows = c.execute(
            "SELECT * FROM conversations WHERE user_id = ? ORDER BY id DESC", (user_id,)
        ).fetchall()
        return [dict(r) for r in rows]


def rename_conversation(conv_id, user_id, title):
    with get_conn() as c:
        c.execute(
            "UPDATE conversations SET title = ? WHERE id = ? AND user_id = ?",
            (title, conv_id, user_id),
        )


def delete_conversation(conv_id, user_id):
    with get_conn() as c:
        c.execute("DELETE FROM conversations WHERE id = ? AND user_id = ?", (conv_id, user_id))


def conversation_belongs_to(conv_id, user_id) -> bool:
    with get_conn() as c:
        row = c.execute(
            "SELECT 1 FROM conversations WHERE id = ? AND user_id = ?", (conv_id, user_id)
        ).fetchone()
        return row is not None


def add_message(conv_id, role, content, meta=None) -> int:
    with get_conn() as c:
        return c.execute(
            "INSERT INTO messages(conversation_id, role, content, meta) VALUES(?,?,?,?)",
            (conv_id, role, content, json.dumps(meta or {})),
        ).lastrowid


def get_messages(conv_id):
    with get_conn() as c:
        rows = c.execute(
            "SELECT * FROM messages WHERE conversation_id = ? ORDER BY id", (conv_id,)
        ).fetchall()
    out = []
    for r in rows:
        d = dict(r)
        try:
            d["meta"] = json.loads(d["meta"])
        except ValueError:
            d["meta"] = {}
        out.append(d)
    return out


# ---------------- long-term memory ----------------
def add_memory(user_id, fact) -> int:
    fact = fact.strip()
    with get_conn() as c:
        existing = c.execute(
            "SELECT id FROM memories WHERE user_id = ? AND lower(fact) = lower(?)",
            (user_id, fact),
        ).fetchone()
        if existing:
            return existing["id"]
        return c.execute(
            "INSERT INTO memories(user_id, fact) VALUES(?,?)", (user_id, fact)
        ).lastrowid


def list_memories(user_id):
    with get_conn() as c:
        rows = c.execute(
            "SELECT * FROM memories WHERE user_id = ? ORDER BY id", (user_id,)
        ).fetchall()
        return [dict(r) for r in rows]


def delete_memory(memory_id, user_id):
    with get_conn() as c:
        c.execute("DELETE FROM memories WHERE id = ? AND user_id = ?", (memory_id, user_id))


# ---------------- documents (RAG knowledge base) ----------------
def add_document(filename, chunks, user_id=None, private=False) -> int:
    """chunks = [(page, text), ...]. private=True: sirf us user ka personal document."""
    with get_conn() as c:
        doc_id = c.execute(
            "INSERT INTO documents(filename, uploaded_by, is_private) VALUES(?,?,?)",
            (filename, user_id, 1 if private else 0),
        ).lastrowid
        c.executemany(
            "INSERT INTO chunks(document_id, page, text) VALUES(?,?,?)",
            [(doc_id, page, text) for page, text in chunks],
        )
        return doc_id


def list_documents(user_id=None):
    """user_id None: shared college documents. user_id diya: sirf us user ke personal documents."""
    if user_id is None:
        where, params = "d.is_private = 0", ()
    else:
        where, params = "d.is_private = 1 AND d.uploaded_by = ?", (user_id,)
    with get_conn() as c:
        rows = c.execute(
            f"""SELECT d.id, d.filename, d.created_at, COUNT(k.id) AS chunk_count
               FROM documents d LEFT JOIN chunks k ON k.document_id = d.id
               WHERE {where}
               GROUP BY d.id ORDER BY d.id DESC""",
            params,
        ).fetchall()
        return [dict(r) for r in rows]


def delete_document(doc_id, user_id=None):
    """user_id None: shared document delete (admin). user_id diya: sirf apna personal document."""
    with get_conn() as c:
        if user_id is None:
            c.execute("DELETE FROM documents WHERE id = ? AND is_private = 0", (doc_id,))
        else:
            c.execute(
                "DELETE FROM documents WHERE id = ? AND is_private = 1 AND uploaded_by = ?",
                (doc_id, user_id),
            )


def all_chunks(user_id=None, doc_id=None):
    """user_id None: shared chunks. user_id diya: sirf us user ke personal chunks (doc_id se filter)."""
    if user_id is None:
        where, params = "d.is_private = 0", []
    else:
        where, params = "d.is_private = 1 AND d.uploaded_by = ?", [user_id]
        if doc_id is not None:
            where += " AND d.id = ?"
            params.append(doc_id)
    with get_conn() as c:
        rows = c.execute(
            f"""SELECT k.id, k.page, k.text, d.filename
               FROM chunks k JOIN documents d ON d.id = k.document_id
               WHERE {where} ORDER BY k.id""",
            params,
        ).fetchall()
        return [dict(r) for r in rows]


def chunks_signature():
    """Index ko dobara banana hai ya nahi, ye pata karne ke liye."""
    with get_conn() as c:
        row = c.execute(
            """SELECT COUNT(*) AS n, COALESCE(MAX(k.id),0) AS m FROM chunks k
               JOIN documents d ON d.id = k.document_id WHERE d.is_private = 0"""
        ).fetchone()
        return (row["n"], row["m"])


# ---------------- stats (dashboard) ----------------
def stats(user_id=None):
    with get_conn() as c:
        s = {
            "users": c.execute("SELECT COUNT(*) FROM users").fetchone()[0],
            "documents": c.execute("SELECT COUNT(*) FROM documents WHERE is_private = 0").fetchone()[0],
            "chunks": c.execute(
                """SELECT COUNT(*) FROM chunks k JOIN documents d ON d.id = k.document_id
                   WHERE d.is_private = 0"""
            ).fetchone()[0],
            "conversations": c.execute("SELECT COUNT(*) FROM conversations").fetchone()[0],
            "messages": c.execute("SELECT COUNT(*) FROM messages").fetchone()[0],
        }
        if user_id is not None:
            s["my_conversations"] = c.execute(
                "SELECT COUNT(*) FROM conversations WHERE user_id = ?", (user_id,)
            ).fetchone()[0]
            s["my_messages"] = c.execute(
                """SELECT COUNT(*) FROM messages m JOIN conversations v ON v.id = m.conversation_id
                   WHERE v.user_id = ? AND m.role = 'user'""",
                (user_id,),
            ).fetchone()[0]
            s["my_memories"] = c.execute(
                "SELECT COUNT(*) FROM memories WHERE user_id = ?", (user_id,)
            ).fetchone()[0]
        return s


def messages_per_day(user_id=None):
    q = """SELECT substr(m.created_at,1,10) AS day, COUNT(*) AS n
           FROM messages m JOIN conversations v ON v.id = m.conversation_id
           WHERE m.role = 'user' {where} GROUP BY day ORDER BY day"""
    with get_conn() as c:
        if user_id is None:
            rows = c.execute(q.format(where="")).fetchall()
        else:
            rows = c.execute(q.format(where="AND v.user_id = ?"), (user_id,)).fetchall()
        return [dict(r) for r in rows]
