"""Read and validate local API configuration from .env."""
from pathlib import Path
from pydantic import Field, SecretStr, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

BASE_DIR = Path(__file__).resolve().parent

class Settings(BaseSettings):
    ECOMMERCE_API_URL: str = Field(min_length=1)
    ECOMMERCE_API_KEY: SecretStr

    model_config = SettingsConfigDict(
        env_file=BASE_DIR / ".env", env_file_encoding="utf-8",
        extra="ignore", hide_input_in_errors=True,
    )

    @field_validator("ECOMMERCE_API_URL")
    @classmethod
    def check_url(cls, value):
        value = value.strip()
        if not value.startswith(("http://", "https://")):
            raise ValueError("API URL must start with http:// or https://")
        return value

    @field_validator("ECOMMERCE_API_KEY")
    @classmethod
    def check_key(cls, value):
        key = value.get_secret_value().strip()
        if not key:
            raise ValueError("API key cannot be empty")
        return SecretStr(key)


def get_settings():
    config = Settings()
    return config.ECOMMERCE_API_URL, config.ECOMMERCE_API_KEY.get_secret_value()
