"""Print one value from config/models.toml:  .venv/bin/python scripts/model_profile.py e4b base_rev"""
import sys
import tomllib
from pathlib import Path

p = tomllib.loads((Path(__file__).resolve().parent.parent / "config/models.toml").read_text())
name, key = sys.argv[1:3]
v = p[name][key]
print(v if not isinstance(v, dict) else " ".join(f"{k}={x}" for k, x in v.items()))
