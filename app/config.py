from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file='.env', env_file_encoding='utf-8', extra='ignore')

    redis_url: str = 'redis://redis:6379/0'
    postgres_dsn: str = 'dbname=lpr user=lpr password=lpr host=postgres port=5432'

    video_source: str = 'sample.mp4'
    frame_queue_key: str = 'frame_queue'
    events_channel: str = 'events'

    plate_model_path: str = 'models/license_plate_detector.pt'
    detector_conf_threshold: float = 0.35

    frame_width: int = 1920
    frame_height: int = 1080
    read_fps_limit: int = 15
    queue_max_len: int = 120

    debug_frames_dir: str = 'debug_frames'
    debug_enabled: bool = True

    api_host: str = '0.0.0.0'
    api_port: int = 8000


settings = Settings()
