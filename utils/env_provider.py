from __future__ import annotations
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(next(p for p in _Path(__file__).resolve().parents if (p / "project_paths.py").is_file())))
import os
from pathlib import Path
from typing import Any
from utils.api_client import ProviderConfig

def read_env_file(path: Path) -> dict[str, str]:
    values: dict[str, str] = {}
    if not path.is_file():
        return values
    for raw in path.read_text(encoding='utf-8-sig').splitlines():
        line = raw.strip()
        if not line or line.startswith('#') or '=' not in line:
            continue
        key, value = line.split('=', 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key and value:
            values[key] = value
    return values
MODEL_ALIAS_KEYS = {'model1': 'Model1_MODEL', 'model2': 'Model2_MODEL', 'model3': 'Model3_MODEL', 'model4': 'Model4_MODEL', 'model5': 'Model5_MODEL'}

def load_model_alias(env_path: Path, alias: str) -> tuple[ProviderConfig, dict[str, Any]]:
    """Load one shared-endpoint Model1–Model5 entry.

    Existing OPENAI_* settings stay the default for the frozen experiments.
    This helper is only for an explicit alias selection.
    """
    if alias not in MODEL_ALIAS_KEYS:
        raise ValueError(f"unknown model alias {alias}; expected one of {', '.join(MODEL_ALIAS_KEYS)}")
    file_values = read_env_file(env_path)
    key = os.environ.get('Model_API_KEY') or file_values.get('Model_API_KEY')
    base_url = os.environ.get('Model_BASE_URL') or file_values.get('Model_BASE_URL')
    model_key = MODEL_ALIAS_KEYS[alias]
    model = os.environ.get(model_key) or file_values.get(model_key)
    missing = [name for name, value in (('Model_API_KEY', key), ('Model_BASE_URL', base_url), (model_key, model)) if not value]
    if missing:
        raise RuntimeError(f"Missing model-alias configuration in process environment or {env_path}: {', '.join(missing)}")
    provider = ProviderConfig(str(key), str(base_url).rstrip('/'), str(model))
    public = {'provider': 'openai_compatible', 'model': str(model), 'model_alias': alias, 'model_env_key': model_key, 'base_url_configured': True, 'api_key_configured': True, 'credentials_stored': False, 'configuration_source': str(env_path.resolve()), 'temperature': 0}
    return (provider, public)

def load_provider_from_env_file(env_path: Path) -> tuple[ProviderConfig, dict[str, Any]]:
    file_values = read_env_file(env_path)
    key = os.environ.get('OPENAI_API_KEY') or file_values.get('OPENAI_API_KEY')
    base_url = os.environ.get('OPENAI_BASE_URL') or file_values.get('OPENAI_BASE_URL')
    model = os.environ.get('OPENAI_MODEL') or file_values.get('OPENAI_MODEL')
    missing = [name for name, value in (('OPENAI_API_KEY', key), ('OPENAI_BASE_URL', base_url), ('OPENAI_MODEL', model)) if not value]
    if missing:
        raise RuntimeError(f"Missing required API configuration in process environment or {env_path}: {', '.join(missing)}")
    provider = ProviderConfig(str(key), str(base_url).rstrip('/'), str(model))
    public = {'provider': 'openai_compatible', 'model': str(model), 'base_url_configured': True, 'api_key_configured': True, 'credentials_stored': False, 'configuration_source': str(env_path.resolve()), 'process_environment_overrides_file': True}
    return (provider, public)
