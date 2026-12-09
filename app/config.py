"""Application configuration loaded from environment variables and `.env`."""

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Runtime settings for Meko MCP connectivity, Gemini LLM calls, and triage gating."""

    # Meko Context Engine MCP endpoint and target datapack (name or UUID).
    meko_mcp_url: str = "https://mcp.mekodata.ai/mcp"
    meko_api_key: str
    meko_datapack_id: str

    # Gemini API credentials, model choice, and client-side rate limiting.
    gemini_api_key: str
    llm_model: str = "gemini-3.5-flash-lite"
    llm_retry_attempts: int = 5
    llm_rpm_limit: float = 4.0

    # Minimum match quality / score for Tier-1 to resolve without escalating
    triage_min_memory_score: float = 0.78

    model_config = SettingsConfigDict(env_file=".env", extra="ignore")


settings = Settings()