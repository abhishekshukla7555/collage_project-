"""Signup / login. Password kabhi plain text mein save nahi hota (bcrypt hash)."""
import re

import bcrypt

import db

EMAIL_RE = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")


def hash_password(password: str) -> str:
    return bcrypt.hashpw(password.encode("utf-8"), bcrypt.gensalt()).decode("utf-8")


def verify_password(password: str, password_hash: str) -> bool:
    try:
        return bcrypt.checkpw(password.encode("utf-8"), password_hash.encode("utf-8"))
    except ValueError:
        return False


def signup(name: str, email: str, password: str):
    """Returns (ok, message, user_dict_or_None). Pehla user admin banta hai."""
    name, email = name.strip(), email.strip().lower()
    if len(name) < 2:
        return False, "Naam kam se kam 2 letters ka likho.", None
    if not EMAIL_RE.match(email):
        return False, "Email sahi format mein likho.", None
    if len(password) < 6:
        return False, "Password kam se kam 6 characters ka hona chahiye.", None
    if db.get_user_by_email(email):
        return False, "Is email se account pehle se bana hua hai.", None
    role = "admin" if db.count_users() == 0 else "student"
    db.create_user(name, email, hash_password(password), role)
    return True, "Account ban gaya!", db.get_user_by_email(email)


def login(email: str, password: str):
    """Returns (ok, message, user_dict_or_None)."""
    user = db.get_user_by_email(email.strip().lower())
    if not user or not verify_password(password, user["password_hash"]):
        return False, "Email ya password galat hai.", None
    return True, "Login ho gaya!", user
