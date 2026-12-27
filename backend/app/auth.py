"""Guests, sign up, log in, log out.

  - Passwords are stored as Argon2 hashes. A hash can be checked but not reversed.
  - Logging in creates a random session token. The browser keeps the token in a
    cookie; the database keeps only its hash, so a leaked database can't be
    used to log in.
  - The cookie is HttpOnly (page scripts can't read it) and SameSite=Lax (other
    sites can't send POST requests with it).
  - A guest gets the same kind of session. Their chats move with them when they
    sign up or log in.
"""
import hashlib
import secrets
import time
from collections import defaultdict, deque
from functools import lru_cache

from fastapi import APIRouter, Cookie, Depends, HTTPException, Request, Response
from pwdlib import PasswordHash
from pydantic import BaseModel, EmailStr, Field

from .config import settings
from .db import Database

COOKIE = "kanakku_session"
hasher = PasswordHash.recommended()
router = APIRouter(prefix="/api/auth")


@lru_cache
def get_db() -> Database:
    return Database(settings.database_url, settings.embed_dims)


class RateLimiter:
    """At most `limit` hits per minute per key. In memory, so it works for one server process."""

    def __init__(self):
        self.hits: dict[str, deque] = defaultdict(deque)

    def check(self, key: str, limit: int) -> None:
        now, hits = time.monotonic(), self.hits[key]
        while hits and now - hits[0] > 60:
            hits.popleft()
        if len(hits) >= limit:
            raise HTTPException(429, "Too many tries. Wait a minute and try again.")
        hits.append(now)


limiter = RateLimiter()


class Login(BaseModel):
    email: EmailStr
    password: str = Field(min_length=1, max_length=128)


class Signup(BaseModel):
    email: EmailStr
    password: str = Field(min_length=8, max_length=128)


def _hash(token: str) -> str:
    # The token is long and random, so a fast hash is enough. Passwords need Argon2.
    return hashlib.sha256(token.encode()).hexdigest()


def guest_key(user: dict) -> str:
    return f"guest:{user['id']}"


def describe(user: dict, db: Database) -> dict:
    """What the browser needs to know about the current user."""
    guest = user["email"] is None
    left = max(0, settings.guest_messages - db.guest_messages_used(guest_key(user))) if guest else None
    return {"email": user["email"], "guest": guest, "messages_left": left}


def _start_session(response: Response, db: Database, user: dict, old_token: str | None) -> dict:
    db.delete_expired()
    if old_token:  # a new login always gets a new token
        db.delete_session(_hash(old_token))
    token = secrets.token_urlsafe(32)
    hours = settings.guest_hours if user["email"] is None else settings.session_days * 24
    db.add_session(_hash(token), user["id"], hours)
    response.set_cookie(COOKIE, token, max_age=hours * 3600, httponly=True,
                        samesite="lax", secure=settings.secure_cookies)
    return describe(user, db)


def _limit(request: Request) -> None:
    limiter.check(f"auth:{request.client.host if request.client else '?'}", settings.logins_per_minute)


def optional_user(kanakku_session: str | None = Cookie(None), db=Depends(get_db)) -> dict | None:
    return db.session_user(_hash(kanakku_session)) if kanakku_session else None


def current_user(user=Depends(optional_user)) -> dict:
    """Add `user=Depends(current_user)` to a route to require a guest or an account."""
    if not user:
        raise HTTPException(401, "Your session has ended. Log in or start again as a guest.")
    return user


@router.post("/guest", dependencies=[Depends(_limit)])
def start_guest(response: Response, user=Depends(optional_user), db=Depends(get_db)):
    if user:  # already a guest or logged in, for example in another tab
        return describe(user, db)
    return _start_session(response, db, db.create_guest(settings.guest_hours), None)


@router.post("/signup", dependencies=[Depends(_limit)])
def signup(body: Signup, response: Response, current=Depends(optional_user),
           kanakku_session: str | None = Cookie(None), db=Depends(get_db)):
    email, password_hash = body.email.lower(), hasher.hash(body.password)
    if current and current["email"] is None:
        user = db.upgrade_guest(current["id"], email, password_hash)
    else:
        user = db.create_user(email, password_hash)
    if not user:
        raise HTTPException(409, "That email already has an account. Log in instead.")
    return _start_session(response, db, user, kanakku_session)


@lru_cache
def _dummy_hash() -> str:
    return hasher.hash(secrets.token_urlsafe(16))


@router.post("/login", dependencies=[Depends(_limit)])
def login(body: Login, response: Response, current=Depends(optional_user),
          kanakku_session: str | None = Cookie(None), db=Depends(get_db)):
    user = db.find_user(body.email.lower())
    # Check a dummy hash for unknown emails, so both cases take the same time.
    ok = hasher.verify(body.password, user["password_hash"] if user else _dummy_hash())
    if not (user and ok):
        raise HTTPException(401, "That email and password don't match.")
    if current and current["email"] is None:
        db.merge_guest(current["id"], user["id"])
    return _start_session(response, db, user, kanakku_session)


@router.post("/logout", status_code=204)
def logout(response: Response, user=Depends(optional_user), kanakku_session: str | None = Cookie(None),
           db=Depends(get_db)):
    if user and user["email"] is None:
        db.delete_user(user["id"])  # a guest can't come back, so delete their chats now
    elif kanakku_session:
        db.delete_session(_hash(kanakku_session))
    response.delete_cookie(COOKIE)


@router.get("/me")
def me(user=Depends(current_user), db=Depends(get_db)):
    return describe(user, db)


class DeleteAccount(BaseModel):
    password: str = Field(max_length=128)


@router.post("/delete-account", status_code=204, dependencies=[Depends(_limit)])
def delete_account(body: DeleteAccount, response: Response, user=Depends(current_user), db=Depends(get_db)):
    """Removes the user and, through ON DELETE CASCADE, everything they own."""
    if user["email"] is None:
        raise HTTPException(400, "Guests don't have an account to delete.")
    if not hasher.verify(body.password, db.find_user(user["email"])["password_hash"]):
        raise HTTPException(403, "That password isn't right.")
    db.delete_user(user["id"])
    response.delete_cookie(COOKIE)
