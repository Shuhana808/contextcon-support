from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    meko_mcp_url: str = "https://mcp.mekodata.ai/mcp"
    meko_api_key: str
    meko_datapack_id: str

    openai_api_key: str
    llm_model: str = "gpt-4o-mini"

    # Minimum match quality / score for Tier-1 to resolve without escalating
    triage_min_memory_score: float = 0.78

    model_config = SettingsConfigDict(env_file=".env", extra="ignore")


settings = Settings()