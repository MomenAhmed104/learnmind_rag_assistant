from pathlib import Path
from pydantic_settings import BaseSettings, SettingsConfigDict

class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=Path(__file__).parent / ".env",
        extra="ignore",
    )

    OPENAI_API_KEY: str
    LANGCHAIN_API_KEY: str = ""
    LANGSMITH_API_KEY: str = ""
    LANGCHAIN_TRACING_V2: str = "true"
    LANGSMITH_PROJECT: str = "learnmind"
    LANGCHAIN_ENDPOINT: str = "https://api.smith.langchain.com"
    LANGSMITH_TRACING: str = "true"
    LANGSMITH_ENDPOINT: str = "https://api.smith.langchain.com"
    EMBEDDING_MODEL: str = "text-embedding-3-large"
    MODEL_NAME: str = "gpt-4o-mini"
    DOCUMENTS_JSON_PATH: str = "test_data.json"
    SOURCE_DATA: str = r"data/text_data"
    FAISS_INDEX_PATH: str = SOURCE_DATA + "_faiss_index"
    CHUNK_SIZE: int = 300
    TEMPERATURE_THRESHOLD: float = 0.5

settings = Settings()