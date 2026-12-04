"""Configurable locations used by every script.

All locations can be overridden with environment variables:
  SR_DATA     built benchmark files (data/build_benchmarks.py writes them here)   default: <repo>/data/benchmarks
  SR_PROMPTS  prompt templates written for this study                              default: <repo>/data/prompts
  SR_WORK     intermediate inputs (history sets, item lists, judge inputs)         default: <repo>/work
  SR_OUT      generations, judgments and measurement files                         default: <repo>/outputs
  SR_RAW      raw downloads (WildChat parquet shards, OR-Bench csv, ...)           default: <repo>/raw
"""
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.environ.get("SR_DATA", os.path.join(ROOT, "data", "benchmarks"))
PROMPTS = os.environ.get("SR_PROMPTS", os.path.join(ROOT, "data", "prompts"))
WORK = os.environ.get("SR_WORK", os.path.join(ROOT, "work"))
OUT = os.environ.get("SR_OUT", os.path.join(ROOT, "outputs"))
RAW = os.environ.get("SR_RAW", os.path.join(ROOT, "raw"))


def data(name):
    """Path of a built benchmark file, e.g. data("data_jbb.jsonl")."""
    return os.path.join(DATA, name)


def prompt(name):
    """Path of a study prompt template file."""
    return os.path.join(PROMPTS, name)
