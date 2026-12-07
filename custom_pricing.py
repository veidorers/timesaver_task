import csv
from dataclasses import dataclass
from pathlib import Path
from statistics import median
from typing import Any

from config import CUSTOM_PRICES_FILE, PRICE_DIVISOR
from optimizer import PortfolioSummary
from stats import _to_float


@dataclass
class CustomPriceCandidate:
    market_hash_name: str
    quantity: int
    avg_buy_price: float
    current_target: float
    custom_price: float
    price_change_pct: float
    target_above_median_pct: float
    competitor_prices_str: str


def find_top_custom_prices(
    summary: PortfolioSummary,
    prices_200: list[dict[str, Any]],
    history_200: dict[str, Any],
    metas_200: list[dict[str, Any]],
    top_n: int = 3,
) -> list[CustomPriceCandidate]:
    """Выбирает позиции, где таргет сильнее всего превышает медиану конкурентов."""
    # История и метаданные сохранены в сигнатуре для вызова из main.py.
    prices_map = {p["market_hash_name"]: p for p in prices_200}
    candidates: list[CustomPriceCandidate] = []

    with_competitors = 0
    above_median = 0

    for agg in summary.aggregated_items:
        name = agg.market_hash_name
        price_item = prices_map.get(name)
        if not price_item:
            continue

        comp_prices: dict[str, float] = {}
        for p in price_item.get("prices", []):
            provider = p.get("provider_key", "")
            raw_price = _to_float(p.get("price"))
            count = int(p.get("count") or 0)
            if provider.endswith("_buy") or raw_price is None or raw_price <= 0 or count <= 0:
                continue
            price_usd = float(raw_price) / PRICE_DIVISOR
            comp_prices[provider] = min(price_usd, comp_prices.get(provider, price_usd))

        if not comp_prices:
            continue

        with_competitors += 1
        market_median = median(comp_prices.values())
        custom_price = round(market_median, 2)
        if custom_price >= agg.target_price:
            continue
        above_median += 1
        if custom_price <= agg.avg_buy_price:
            continue

        target_above_median = agg.target_price / market_median - 1
        comp_str = ", ".join(
            f"{provider}: ${price:.2f}"
            for provider, price in sorted(comp_prices.items(), key=lambda offer: offer[1])
        )
        candidates.append(
            CustomPriceCandidate(
                market_hash_name=name,
                quantity=agg.quantity,
                avg_buy_price=agg.avg_buy_price,
                current_target=agg.target_price,
                custom_price=custom_price,
                price_change_pct=custom_price / agg.target_price - 1,
                target_above_median_pct=target_above_median,
                competitor_prices_str=comp_str,
            )
        )

    candidates.sort(key=lambda candidate: candidate.target_above_median_pct, reverse=True)
    selected = candidates[:top_n]
    return selected


def save_custom_prices_csv(
    candidates: list[CustomPriceCandidate],
    filepath: Path = CUSTOM_PRICES_FILE,
) -> None:
    """Сохраняет выбранные позиции с индивидуальной ценой в CSV."""
    filepath.parent.mkdir(parents=True, exist_ok=True)
    headers = [
        "Позиция",
        "Количество",
        "Средняя цена закупки",
        "Текущий таргет",
        "Своя цена",
        "Изменение цены",
        "Цены конкурентов",
    ]

    with filepath.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f, delimiter=";")
        writer.writerow(headers)

        for c in candidates:
            writer.writerow([
                c.market_hash_name,
                c.quantity,
                f"{c.avg_buy_price:.2f}",
                f"{c.current_target:.2f}",
                f"{c.custom_price:.2f}",
                f"{c.price_change_pct:+.2%}",
                c.competitor_prices_str,
            ])