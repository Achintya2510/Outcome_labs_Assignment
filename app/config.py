from functools import lru_cache
from pathlib import Path

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

ALLOWED_MODELS = {
    "google/gemini-3.8-flash",
    "google/gemini-3.1-pro-preview",
    "anthropic/claude-haiku-5.5",
    "anthropic/claude-sonnet-5.5",
    "openai/gpt-6-luna",
    "openai/gpt-6.1-sol",
    "z-ai/glm-5.3-flash",
    "qwen/qwen3-vl-235b-a22b-instruct",
    "deepseek/deepseek-v3.2",
}


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    llm_base_url: str = Field(alias="LLM_BASE_URL")
    llm_api_key: str = Field(alias="LLM_API_KEY")
    primary_model: str = Field("google/gemini-3.8-flash", alias="PRIMARY_MODEL")
    scan_model: str = Field("z-ai/glm-5.3-flash", alias="SCAN_MODEL")
    strong_model: str = Field("openai/gpt-6.1-sol", alias="STRONG_MODEL")
    max_workers: int = Field(4, alias="MAX_WORKERS", ge=1, le=10)
    max_llm_concurrency: int = Field(4, alias="MAX_LLM_CONCURRENCY", ge=1, le=10)
    job_timeout_seconds: int = Field(1700, alias="JOB_TIMEOUT_SECONDS", ge=60, le=1790)
    data_dir: Path = Field(Path("data"), alias="DATA_DIR")

    @field_validator("primary_model", "scan_model", "strong_model")
    @classmethod
    def listed_model_only(cls, value: str) -> str:
        if value not in ALLOWED_MODELS:
            raise ValueError(f"model is not permitted by the assignment: {value}")
        return value

    @property
    def upload_dir(self) -> Path:
        return self.data_dir / "uploads"

    @property
    def database_path(self) -> Path:
        return self.data_dir / "jobs.db"


@lru_cache
def get_settings() -> Settings:
    return Settings()  # type: ignore[call-arg]

