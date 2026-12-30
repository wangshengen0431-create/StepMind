"""
StepMind（思辨学伴）配置加载与双模式路由（默认 DEMO_MODE=true 零 Key 兜底）
"""
import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
STATIC_DIR = BASE_DIR / "static"
EVAL_DIR = BASE_DIR / "eval"
DB_PATH = BASE_DIR / "stepmind.sqlite"


def _load_env_file(env_path: Path) -> None:
    """Load .env via python-dotenv if available, else lightweight built-in parser."""
    if not env_path.exists():
        return
    try:
        from dotenv import load_dotenv  # type: ignore

        load_dotenv(dotenv_path=str(env_path), override=False)
        return
    except ImportError:
        pass

    for raw in env_path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, val = line.split("=", 1)
        key = key.strip()
        val = val.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = val


_load_env_file(BASE_DIR / ".env")


class Settings:
    def __init__(self) -> None:
        self.refresh()

    def refresh(self) -> None:
        raw_demo = os.getenv("DEMO_MODE", "true").strip().lower()
        self.llm_base_url = os.getenv("LLM_BASE_URL", "https://api.deepseek.com/v1").strip().rstrip("/")
        self.llm_api_key = os.getenv("LLM_API_KEY", "").strip()
        self.reasoning_model = os.getenv("REASONING_MODEL", "deepseek-chat").strip()

        self.vlm_base_url = os.getenv("VLM_BASE_URL", self.llm_base_url).strip().rstrip("/")
        self.vlm_api_key = os.getenv("VLM_API_KEY", self.llm_api_key).strip()
        self.vlm_model = os.getenv("VLM_MODEL", "qwen-vl-max").strip()

        self.port = int(os.getenv("PORT", "8000"))

        # Automatic fallback to demo mode when API key is missing
        if raw_demo in ("1", "true", "yes", "on") or not self.llm_api_key:
            self.demo_mode = True
        else:
            self.demo_mode = False

    @property
    def run_mode(self) -> str:
        return "demo" if self.demo_mode else "live"

    @property
    def vlm_live_enabled(self) -> bool:
        return (not self.demo_mode) and bool(self.vlm_api_key)


settings = Settings()
