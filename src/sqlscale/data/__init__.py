"""Benchmark loaders: Spider (train, dev) and BIRD (dev only)."""

from sqlscale.data.bird import load_bird_dev
from sqlscale.data.spider import load_spider
from sqlscale.data.types import Example

__all__ = ["Example", "load_bird_dev", "load_spider"]
