from functools import lru_cache
from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    llm_base_url: str = Field(alias="LLM_BASE_URL")
    llm_api_key: str = Field(alias="LLM_API_KEY")
    primary_model: str = Field("google/gemini-3.8-flash", alias="PRIMARY_MODEL")
    strong_model: str = Field("openai/gpt-6.1-sol", alias="STRONG_MODEL")
    max_workers: int = Field(4, alias="MAX_WORKERS", ge=1, le=10)
    max_llm_concurrency: int = Field(4, alias="MAX_LLM_CONCURRENCY", ge=1, le=10)
    job_timeout_seconds: int = Field(1700, alias="JOB_TIMEOUT_SECONDS", ge=60, le=1790)
    data_dir: Path = Field(Path("data"), alias="DATA_DIR")

    @property
    def upload_dir(self) -> Path:
        return self.data_dir / "uploads"

    @property
    def database_path(self) -> Path:
        return self.data_dir / "jobs.db"


@lru_cache
def get_settings() -> Settings:
    return Settings()  # type: ignore[call-arg]

