from pydantic_settings import BaseSettings
from typing import List


class Settings(BaseSettings):
    # Server
    HOST: str = "0.0.0.0"
    PORT: int = 8000
    DEBUG: bool = True
    
    # CORS
    ALLOWED_ORIGINS: str = "http://localhost:5173,http://localhost:3000"
    
    # Model
    MODEL_PATH: str = "models/pneumonia_detector.keras"
    CONFIDENCE_THRESHOLD: float = 0.7
    
    # Image Processing
    MAX_IMAGE_SIZE: int = 5242880  # 5MB
    ALLOWED_EXTENSIONS: str = "jpg,jpeg,png"
    IMG_HEIGHT: int = 224
    IMG_WIDTH: int = 224
    
    # API
    API_VERSION: str = "v1"
    API_TITLE: str = "Pneumonia AI Diagnosis API"
    API_DESCRIPTION: str = "AI-powered chest X-ray pneumonia detection system"
    
    @property
    def cors_origins(self) -> List[str]:
        return [origin.strip() for origin in self.ALLOWED_ORIGINS.split(",")]
    
    @property
    def allowed_extensions_list(self) -> List[str]:
        return [ext.strip() for ext in self.ALLOWED_EXTENSIONS.split(",")]
    
    class Config:
        env_file = ".env"
        case_sensitive = True


settings = Settings()
