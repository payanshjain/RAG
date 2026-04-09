from dataclasses import dataclass
from typing import List, Optional


@dataclass(frozen=True)
class APIConfig:
    """Configuration for the FastAPI server."""
    
    # Server
    host: str = "0.0.0.0"
    port: int = 8000
    reload: bool = True             # Auto-reload on code changes (dev only)
    
    # CORS
    cors_enabled: bool = True
    cors_origins: List[str] = None  # Default set in __post_init__
    
    # Auth
    auth_enabled: bool = False      # Disabled by default
    api_key: Optional[str] = None   # Load from env if auth_enabled
    
    # Observability
    logging_level: str = "INFO"
    log_requests: bool = True       # Log every request
    
    def __post_init__(self):
        if self.cors_origins is None:
            # Default CORS origins for local dev
            object.__setattr__(self, 'cors_origins', [
                "http://localhost:3000",
                "http://localhost:8000",
            ])
