"""
Configuration models using Pydantic.
"""

import os
from pathlib import Path
from typing import Dict, List, Optional, Any
from pydantic import BaseModel, Field, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict
import yaml


class ProviderModelConfig(BaseModel):
    """Configuration for a specific model within a provider."""
    name: str
    type: str = Field(..., description="Model type: 'heavy' or 'light'")
    tasks: List[str] = Field(default_factory=list, description="Tasks this model handles")
    max_tpm: int = Field(..., description="Tokens per minute limit")
    max_rpm: int = Field(..., description="Requests per minute limit")
    pricing: Dict[str, float] = Field(default_factory=lambda: {"input": 0.0, "output": 0.0}, description="Pricing per 1K tokens with input and output rates")


class ProviderConfig(BaseModel):
    """Configuration for an LLM provider."""
    enabled: bool = True
    api_key: Optional[str] = None
    base_url: Optional[str] = None
    models: List[ProviderModelConfig] = Field(default_factory=list)

    @field_validator('api_key')
    @classmethod
    def validate_api_key(cls, v, info):
        """Validate API key format if provided."""
        if v is not None:
            if not isinstance(v, str):
                raise ValueError("API key must be a string")
            if not v.strip():
                raise ValueError("API key cannot be empty")
            # Check for common placeholder values
            placeholder_keys = ('your_key_here', 'your_api_key_here', 'sk-...', 'YOUR_API_KEY')
            if v.strip() in placeholder_keys:
                raise ValueError("API key appears to be a placeholder - please set a real API key")
            # Minimum length check (most API keys are at least 20 chars)
            if len(v.strip()) < 10:
                raise ValueError("API key appears too short - please check your API key")
        return v


class RoutingConfig(BaseModel):
    """Routing strategy configuration."""
    strategy: str = Field("smart", description="Routing strategy: smart, cost_optimized, speed_optimized")
    fallback_enabled: bool = True
    max_retries: int = Field(3, ge=1, le=10)
    retry_delay: float = Field(1.0, ge=0.1, description="Initial retry delay in seconds")
    circuit_breaker: Dict[str, Any] = Field(
        default_factory=lambda: {
            "enabled": True,
            "failure_threshold": 5,
            "recovery_timeout": 60,
        }
    )


class ProcessingConfig(BaseModel):
    """Processing configuration."""
    lecture_parallelism: int = Field(2, ge=1, le=10)
    agent_parallelism: bool = False
    batch_size: int = Field(10, ge=1, le=100)
    timeout: int = Field(300, ge=30, description="Timeout per LLM call in seconds")
    cache_ttl: int = Field(3600, description="Cache TTL in seconds")


class IOConfig(BaseModel):
    """Input/Output configuration."""
    input_path: str = "dataset.json"
    output_dir: str = "output"
    temp_dir: str = "temp"
    save_intermediate: bool = True
    formats: List[str] = Field(default_factory=lambda: ["markdown", "pdf", "json"])


class PDFConfig(BaseModel):
    """PDF generation configuration."""
    engine: str = Field("weasyprint", description="PDF engine: weasyprint, reportlab, wkhtmltopdf")
    page_size: str = Field("A4")
    margin: str = Field("1in")
    font: str = Field("DejaVu Sans")
    include_toc: bool = True
    stylesheet: str = Field("styles/pdf.css")


class LoggingConfig(BaseModel):
    """Logging configuration."""
    level: str = Field("INFO", description="Log level: DEBUG, INFO, WARNING, ERROR")
    format: str = Field("json", description="Log format: json, text")
    file: Optional[str] = Field("logs/studyai.log")
    max_size_mb: int = Field(100, ge=1)
    backup_count: int = Field(5, ge=0)
    console: bool = True


class MonitoringConfig(BaseModel):
    """Monitoring configuration."""
    enabled: bool = True
    metrics_file: str = Field("metrics.jsonl")
    track_token_usage: bool = True
    track_costs: bool = True
    track_latency: bool = True


class CacheConfig(BaseModel):
    """Cache configuration."""
    enabled: bool = True
    type: str = Field("file", description="Cache type: redis, file, memory")
    redis_url: Optional[str] = Field("redis://localhost:6379/0")
    file_cache_dir: str = Field("cache")
    default_ttl: int = Field(3600, description="Default TTL in seconds")


class AppConfig(BaseModel):
    """Application-level configuration."""
    name: str = "StudyAI"
    version: str = "1.0.0"
    debug: bool = False
    log_level: str = Field("INFO", description="Overrides logging.level if set")


class Config(BaseSettings):
    """
    Main configuration class that loads from multiple sources.
    Priority: CLI args > env vars > local.yaml > default.yaml
    """
    model_config = SettingsConfigDict(
        env_nested_delimiter='__',
        env_prefix='STUDYAI__',
        case_sensitive=False,
        extra='ignore'
    )

    # Nested configurations
    app: AppConfig = Field(default_factory=AppConfig)
    providers: Dict[str, ProviderConfig] = Field(default_factory=dict)
    routing: RoutingConfig = Field(default_factory=RoutingConfig)
    processing: ProcessingConfig = Field(default_factory=ProcessingConfig)
    io: IOConfig = Field(default_factory=IOConfig)
    pdf: PDFConfig = Field(default_factory=PDFConfig)
    logging: LoggingConfig = Field(default_factory=LoggingConfig)
    monitoring: MonitoringConfig = Field(default_factory=MonitoringConfig)
    cache: CacheConfig = Field(default_factory=CacheConfig)

    @classmethod
    def load_from_yaml(cls, yaml_path: Path) -> Dict[str, Any]:
        """Load configuration from YAML file."""
        if not yaml_path.exists():
            return {}

        try:
            with open(yaml_path, 'r') as f:
                config_dict = yaml.safe_load(f) or {}
        except yaml.YAMLError as e:
            raise ConfigurationError(f"Invalid YAML in {yaml_path}: {e}")

        # Flatten nested dicts for pydantic
        return config_dict

    @classmethod
    def load(cls,
             config_path: Optional[Path] = None,
             local_config_path: Optional[Path] = None) -> 'Config':
        """
        Load configuration from all sources.

        Args:
            config_path: Path to default config (default: config/default.yaml)
            local_config_path: Path to local overrides (default: config/local.yaml)

        Returns:
            Config instance with merged settings
        """
        # Load default config
        if config_path is None:
            config_path = Path("config") / "default.yaml"

        config_dict = cls.load_from_yaml(config_path)

        # Load local overrides
        if local_config_path is None:
            local_config_path = Path("config") / "local.yaml"

        if local_config_path.exists():
            local_dict = cls.load_from_yaml(local_config_path)
            # Deep merge (simple implementation)
            config_dict = cls._deep_merge(config_dict, local_dict)

        # Create instance (will also load from env vars)
        return cls(**config_dict)

    @staticmethod
    def _deep_merge(base: Dict, override: Dict) -> Dict:
        """Deep merge two dictionaries."""
        result = base.copy()
        for key, value in override.items():
            if key in result and isinstance(result[key], dict) and isinstance(value, dict):
                result[key] = Config._deep_merge(result[key], value)
            else:
                result[key] = value
        return result

    def get_provider_config(self, provider_name: str) -> Optional[ProviderConfig]:
        """Get configuration for a specific provider."""
        return self.providers.get(provider_name)

    def get_models_for_task(self, task_type: str) -> List[tuple]:
        """
        Get all models capable of handling a task.

        Returns:
            List of (provider_name, model_config) tuples
        """
        models = []
        for provider_name, provider_config in self.providers.items():
            if not provider_config.enabled:
                continue
            for model_config in provider_config.models:
                if task_type in model_config.tasks or "all" in model_config.tasks:
                    models.append((provider_name, model_config))
        return models

    def get_log_level(self) -> int:
        """Get numeric log level."""
        import logging
        return getattr(logging, self.app.log_level.upper())

    @model_validator(mode='after')
    def resolve_relative_paths(self):
        """Resolve relative paths to absolute based on current working directory."""
        base = Path.cwd()
        # Resolve IO paths
        if not Path(self.io.input_path).is_absolute():
            self.io.input_path = str(base / self.io.input_path)
        if not Path(self.io.output_dir).is_absolute():
            self.io.output_dir = str(base / self.io.output_dir)
        if not Path(self.io.temp_dir).is_absolute():
            self.io.temp_dir = str(base / self.io.temp_dir)
        # Resolve pdf stylesheet
        if self.pdf.stylesheet and not Path(self.pdf.stylesheet).is_absolute():
            self.pdf.stylesheet = str(base / self.pdf.stylesheet)
        # Resolve logging file
        if self.logging.file and not Path(self.logging.file).is_absolute():
            self.logging.file = str(base / self.logging.file)
        # Resolve monitoring metrics_file
        if self.monitoring.metrics_file and not Path(self.monitoring.metrics_file).is_absolute():
            self.monitoring.metrics_file = str(base / self.monitoring.metrics_file)
        # Resolve cache file_cache_dir
        if self.cache.file_cache_dir and not Path(self.cache.file_cache_dir).is_absolute():
            self.cache.file_cache_dir = str(base / self.cache.file_cache_dir)
        return self

    def ensure_directories(self):
        """Create necessary directories."""
        dirs = [
            self.io.output_dir,
            self.io.temp_dir,
            self.logging.file and Path(self.logging.file).parent,
            self.monitoring.metrics_file and Path(self.monitoring.metrics_file).parent,
            self.cache.file_cache_dir,
        ]

        for d in dirs:
            if d:
                Path(d).mkdir(parents=True, exist_ok=True)


def load_config(config_path: Optional[Path] = None) -> Config:
    """
    Convenience function to load configuration.

    Args:
        config_path: Optional path to config file

    Returns:
        Config instance
    """
    return Config.load(config_path=config_path)