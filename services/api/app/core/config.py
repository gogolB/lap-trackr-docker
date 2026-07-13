from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    DATABASE_URL: str = "postgresql+asyncpg://postgres:postgres@db:5432/laptrackr"
    JWT_SECRET: str = "change-me-in-production"
    JWT_ALGORITHM: str = "HS256"
    JWT_EXPIRY_MINUTES: int = 60
    REDIS_URL: str = "redis://redis:6379/0"
    DATA_DIR: str = "/data"
    MODELS_DIR: str = "/data/models"
    CALIBRATION_DIR: str = "/data/calibration"
    CAMERA_SERVICE_URL: str = "http://camera:8001"
    CORS_ORIGINS: str = "*"
    # Shared secret for the cloud grading dispatcher (service-to-service auth
    # on the /internal/* results-ingest endpoints). No default: ingest is
    # disabled (503) until this is set.
    DISPATCH_TOKEN: str | None = None
    # Shared secret for the Stream Deck daemon (service-to-service auth on
    # the /station/* endpoints). No default: the station API is disabled
    # (503) until this is set. The deck never holds user passwords or JWTs;
    # it acts as the "station user" (most recent web login) via this token.
    STATION_TOKEN: str | None = None
    # Route grading jobs to the cloud dispatcher (`cloud_grading_jobs` queue)
    # instead of the local grader (`grading_jobs`). Off by default so nothing
    # changes until the dispatcher is configured and enabled.
    CLOUD_GRADING: bool = False
    # When cloud grading is enabled, ALSO queue every grading job on the
    # local grader (`grading_jobs`) so the Jetson's degraded v1 pipeline
    # produces an instant preliminary result (grading_mode='local_degraded');
    # the authoritative cloud_full result replaces it when it arrives (the
    # /internal ingest precedence guard makes this safe in either order).
    # Has no effect unless CLOUD_GRADING is also true.
    LOCAL_PREVIEW: bool = False
    # Public path prefix nginx serves the API under; used when building
    # browser-facing signed download URLs.
    PUBLIC_API_PREFIX: str = "/api"

    class Config:
        env_file = ".env"
        extra = "ignore"


settings = Settings()
