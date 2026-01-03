from __future__ import annotations
import os
from dotenv import load_dotenv

load_dotenv()

DEMO_MODE: bool = os.getenv("DEMO_MODE", "true").lower() == "true"
OPENAI_API_KEY: str | None = os.getenv("OPENAI_API_KEY")
OPENAI_MODEL: str = os.getenv("OPENAI_MODEL", "gpt-4o-mini")

DATA_DIR = os.path.join(os.getcwd(), "data")
INDEX_PATH = os.path.join(os.getcwd(), "index.json")
