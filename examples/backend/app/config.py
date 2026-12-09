from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    app_name: str = "Smart Task & Document AI Assistant"
    database_url: str = "sqlite:///./smart_tasks.db"

    llm_provider: str = "mock"
    llm_base_url: str = "http://localhost:11434/v1"
    llm_api_key: str = "local-dev-key"
    llm_model: str = "llama3.2"
    llm_timeout_seconds: float = 25.0
    llm_temperature: float = 0.1
    llm_max_retries: int = 2

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )


settings = Settings()