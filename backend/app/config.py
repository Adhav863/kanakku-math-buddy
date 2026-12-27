"""All settings in one place. Values come from backend/.env or the environment."""
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

BACKEND = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=BACKEND / ".env", extra="ignore")

    gemini_api_key: str = ""
    chat_model: str = "gemini-3.5-flash-lite"
    embed_model: str = "gemini-embedding-2"
    embed_dims: int = 768

    # Optional backup, used when Gemini runs out. Leave empty to turn it off.
    groq_api_key: str = ""
    groq_model: str = "openai/gpt-oss-120b"

    database_url: str = ""
    secure_cookies: bool = False
    session_days: int = 30

    top_k: int = 4              # chunks given to the LLM per search
    max_agent_steps: int = 5    # stops the agent looping forever
    history_messages: int = 10  # how much of the chat the LLM sees
    chats_per_minute: int = 20  # per user
    logins_per_minute: int = 10 # per IP address

    # Guests share your free Gemini quota, so they have daily limits.
    guest_hours: int = 24
    guest_messages: int = 10       # per guest
    guest_messages_per_ip: int = 30
    guest_messages_total: int = 200  # for all guests together
    maths_timeout: float = 10   # seconds before a calculation is stopped

    notes_dir: Path = BACKEND / "data" / "notes"
    pdf_dir: Path = BACKEND / "data" / "pdfs"
    storage_dir: Path = BACKEND / "storage"  # only the old index files, which ingest reuses once
    frontend_dist: Path = BACKEND.parent / "frontend" / "dist"


settings = Settings()
