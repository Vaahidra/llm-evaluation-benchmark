"""Pricing table loaded from YAML.

Prices are **user-supplied configuration**, expressed per million tokens. The bundled file
only contains simulated prices for the fake models; nothing in this project claims to know
any vendor's current prices. Check your provider's pricing page and edit your own copy.
"""

from __future__ import annotations

import fnmatch
import math
from dataclasses import dataclass
from importlib import resources
from pathlib import Path
from typing import Any

import yaml


class PricingError(ValueError):
    pass


@dataclass(frozen=True)
class ModelPrice:
    input_per_mtok: float
    output_per_mtok: float

    def cost(self, input_tokens: int, output_tokens: int) -> float:
        return (
            input_tokens * self.input_per_mtok + output_tokens * self.output_per_mtok
        ) / 1_000_000


def _price(value: Any, where: str) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise PricingError(f"{where}: price must be a number") from exc
    if not math.isfinite(number) or number < 0:
        raise PricingError(f"{where}: price must be a finite, non-negative number")
    return number


class PricingTable:
    """Maps pricing keys (``provider/model``) to prices; keys may use ``*`` wildcards.

    Exact keys win over patterns; patterns are tried in file order.
    """

    def __init__(self, prices: dict[str, ModelPrice], currency: str = "USD") -> None:
        self.prices = dict(prices)
        self.currency = currency

    @classmethod
    def from_dict(cls, data: Any, source: str = "<memory>") -> PricingTable:
        if not isinstance(data, dict) or not isinstance(data.get("models"), dict):
            raise PricingError(f"{source}: expected a mapping with a 'models' section")
        prices: dict[str, ModelPrice] = {}
        for key, entry in data["models"].items():
            where = f"{source}: models[{key!r}]"
            if not isinstance(entry, dict):
                raise PricingError(f"{where}: expected input_per_mtok / output_per_mtok")
            prices[str(key)] = ModelPrice(
                input_per_mtok=_price(entry.get("input_per_mtok"), where),
                output_per_mtok=_price(entry.get("output_per_mtok"), where),
            )
        return cls(prices, currency=str(data.get("currency", "USD")))

    @classmethod
    def load(cls, path: str | Path) -> PricingTable:
        path = Path(path)
        with path.open(encoding="utf-8") as fh:
            return cls.from_dict(yaml.safe_load(fh), source=str(path))

    @classmethod
    def bundled(cls) -> PricingTable:
        text = (resources.files("llm_eval_bench.config") / "pricing.yaml").read_text("utf-8")
        return cls.from_dict(yaml.safe_load(text), source="bundled pricing.yaml")

    def lookup(self, key: str) -> ModelPrice | None:
        if key in self.prices:
            return self.prices[key]
        for pattern, price in self.prices.items():
            if fnmatch.fnmatchcase(key, pattern):
                return price
        return None
