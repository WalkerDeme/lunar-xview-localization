import yaml
from dataclasses import dataclass
from typing import Any, Dict

@dataclass
class Config:
    d: Dict[str, Any]

def load_cfg(path: str) -> Config:
    with open(path, "r") as f:
        return Config(yaml.safe_load(f))

def get(cfg: Config, *keys, default=None):
    d = cfg.d
    for k in keys:
        d = d.get(k, {})
    return d if d else default
