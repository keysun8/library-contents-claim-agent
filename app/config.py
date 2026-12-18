from pathlib import Path
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    gemini_api_key: str = ""
    gemini_live_model: str = "gemini-3.8-live"
    gemini_vision_model: str = "gemini-3.8-flash"

    serper_api_key: str = ""
    google_books_api_key: str = ""

    grounding_dino_model: str = "IDEA-Research/grounding-dino-base"
    depth_pro_model: str = "apple/DepthPro-hf"

    default_country: str = "IN"
    default_currency: str = "INR"

    high_value_appraisal_usd: float = 150.0
    spine_id_confidence_threshold: float = 0.72
    blur_laplacian_threshold: float = 85.0
    glare_saturation_ratio: float = 0.12

    data_dir: Path = Path("./runs")

    # Country -> (Google gl code, language hl, preferred local book/retail domains)
    country_market_map: dict = {
        "IN": ("in", "en", ["amazon.in", "flipkart.com", "bookswagon.com", "sapnaonline.com"]),
        "US": ("us", "en", ["amazon.com", "barnesandnoble.com", "bookshop.org", "abebooks.com", "thriftbooks.com"]),
        "GB": ("uk", "en", ["amazon.co.uk", "waterstones.com", "wob.com", "blackwells.co.uk", "abebooks.co.uk"]),
        "CA": ("ca", "en", ["amazon.ca", "indigo.ca", "abebooks.com"]),
        "AU": ("au", "en", ["amazon.com.au", "booktopia.com.au", "dymocks.com.au"]),
        "DE": ("de", "de", ["amazon.de", "thalia.de", "medimops.de", "zvab.com"]),
    }

    # Approximate unit costs for honest cost-per-sweep telemetry (USD)
    cost_gemini_flash_per_1m_in: float = 0.30
    cost_gemini_flash_per_1m_out: float = 1.20
    cost_serper_per_query: float = 0.001


settings = Settings()
settings.data_dir.mkdir(parents=True, exist_ok=True)