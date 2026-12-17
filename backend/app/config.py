from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    app_name: str = "rag-document-assistant"
    database_url: str = "postgresql+psycopg://rag:rag@db:5432/rag"
    redis_url: str = "redis://redis:6379/0"
    jwt_secret: str = "dev-secret-change-me"
    jwt_algorithm: str = "HS256"
    access_token_expire_minutes: int = 60
    upload_dir: str = "uploads"
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    embedding_dim: int = 384
    ollama_host: str = "http://ollama:11434"
    ollama_model: str = "llama3.2"

    model_config = {"env_file": ".env", "extra": "ignore"}


settings = Settings()
