"""Configuration loaded from environment variables."""

import os


# Local API base URL for the /station/* endpoints.
API_URL: str = os.environ.get("API_URL", "http://api:8000")

# Required secret -- the daemon refuses to start without it (see main()).
# Shared with the API service's STATION_TOKEN setting; the deck never holds
# user passwords or JWTs.
STATION_TOKEN: str = os.environ.get("STATION_TOKEN", "")

# How often to fetch GET /station/status (seconds).
POLL_INTERVAL: float = float(os.environ.get("POLL_INTERVAL", "2"))

# Key backlight brightness, 0-100.
BRIGHTNESS: int = int(os.environ.get("BRIGHTNESS", "60"))

# How long to wait between USB discovery attempts when no deck is plugged in.
DEVICE_RETRY_SECONDS: float = float(os.environ.get("DEVICE_RETRY_SECONDS", "5"))

# Timeout for station API calls (start/stop block on the camera service).
HTTP_TIMEOUT_SECONDS: float = float(os.environ.get("HTTP_TIMEOUT_SECONDS", "30"))
