from pydantic_settings import BaseSettings
from pydantic import Field

class Settings(BaseSettings):
    llm_provider: str = Field(default="ollama", alias="LLM_PROVIDER")
    openai_api_key: str | None = Field(default=None, alias="OPENAI_API_KEY")
    ollama_model: str = Field(default="llama3.1", alias="OLLAMA_MODEL")
    embedding_model: str = Field(default="sentence-transformers/all-MiniLM-L6-v2", alias="EMBEDDING_MODEL")

    raw_data_dir: str = "data/raw"
    index_dir: str = "data/index"

    class Config:
        env_file = ".env"
        extra = "ignore"

settings = Settings()
