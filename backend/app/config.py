from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    app_name: str = "rag-document-assistant"
    database_url: str = "postgresql+psycopg://rag:rag@db:5432/rag"
    redis_url: str = "redis://redis:6379/0"
    jwt_secret: str = "dev-secret-change-me"
    jwt_algorithm: str = "HS256"
    access_token_expire_minutes: int = 60
    upload_dir: str = "uploads"
    max_upload_size_mb: int = 10
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    embedding_dim: int = 384
    ollama_host: str = "http://ollama:11434"
    ollama_model: str = "llama3.2"
    # JWT used by the MCP server when a client does not send its own
    # Authorization header (stdio mode and the compose mcp service).
    # Mint one with `python -m app.mcp_server --make-token`.
    mcp_token: str = ""
    mcp_host: str = "127.0.0.1"
    mcp_port: int = 8001

    model_config = {"env_file": ".env", "extra": "ignore"}

    @property
    def max_upload_size_bytes(self) -> int:
        return self.max_upload_size_mb * 1024 * 1024


settings = Settings()
