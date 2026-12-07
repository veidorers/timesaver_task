import csv
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from scipy.stats import poisson

from config import (
    ALPHA_SELL_THROUGH,
    CUSTOM_PRICES_FILE,
    HISTORY_WINDOW_DAYS,
    PRICE_DIVISOR,
    UNSOLD_DISCOUNT,
    WEIGHT_LISTINGS,
    WEIGHT_STEAM,
)
from optimizer import PortfolioSummary


@dataclass
class CustomPriceCandidate:
    market_hash_name: str
    quantity: int
    avg_buy_price: float
    current_target: float
    custom_price: float
    price_change_pct: float
    direction: str
    competitor_prices_str: str
    current_profit: float
    new_profit: float
    profit_gain: float
    rationale: str


def _calc_competitiveness(history_series: dict[str, Any], price: float) -> float:
    if not history_series:
        return 0.0
    sorted_items = sorted(history_series.items(), key=lambda x: str(x[0]))[-HISTORY_WINDOW_DAYS:]
    prices = [float(p) / PRICE_DIVISOR for _, p in sorted_items if p is not None]
    if not prices:
        return 0.0
    return sum(1 for p in prices if p >= price) / len(prices)


def _extract_steam_10d(price_item: dict[str, Any], meta_item: dict[str, Any] | None) -> float | None:
    sources = [price_item, meta_item] if meta_item else [price_item]
    for src in sources:
        for key, scale in (("steam_last_30d", 10 / 30), ("steam_last_7d", 10 / 7), ("steam_last_90d", 10 / 90)):
            val = src.get(key)
            if val is not None and val != "":
                try:
                    num = float(val)
                    if num >= 0:
                        return num * scale
                except (ValueError, TypeError):
                    continue
    return None


def _eval_expected_profit(
    qty: int,
    total_cost: float,
    sell_price: float,
    base_demand: float,
    history_series: dict[str, Any],
) -> float:
    """Рассчитывает ожидаемую прибыль позиции при заданной цене продажи."""
    comp = _calc_competitiveness(history_series, sell_price)
    lambda_i = base_demand * comp
    if lambda_i <= 0:
        return -UNSOLD_DISCOUNT * total_cost

    probs = poisson.sf(list(range(qty)), mu=lambda_i)
    expected_sold = float(sum(probs))
    unsold_salvage = 1.0 - UNSOLD_DISCOUNT
    return (sell_price - unsold_salvage * (total_cost / qty)) * expected_sold - UNSOLD_DISCOUNT * total_cost


def find_top_custom_prices(
    summary: PortfolioSummary,
    prices_200: list[dict[str, Any]],
    history_200: dict[str, Any],
    metas_200: list[dict[str, Any]],
    top_n: int = 3,
) -> list[CustomPriceCandidate]:
    """Подбирает топ-N позиций из портфеля с максимальным приростом прибыли при смене таргета."""
    prices_map = {p["market_hash_name"]: p for p in prices_200}
    metas_map = {m["market_hash_name"]: m for m in metas_200}
    history_data = history_200.get("data", {})

    candidates: list[CustomPriceCandidate] = []

    for agg in summary.aggregated_items:
        name = agg.market_hash_name
        price_item = prices_map.get(name)
        if not price_item:
            continue

        comp_prices: dict[str, float] = {}
        total_listings = 0
        for p in price_item.get("prices", []):
            provider = p.get("provider_key", "")
            raw_price = p.get("price")
            count = int(p.get("count") or 0)
            if provider.endswith("_buy") or raw_price is None or raw_price <= 0 or count <= 0:
                continue
            price_usd = float(raw_price) / PRICE_DIVISOR
            total_listings += count
            comp_prices[provider] = price_usd

        if not comp_prices or total_listings == 0:
            continue

        steam_10d = _extract_steam_10d(price_item, metas_map.get(name))
        if steam_10d is not None:
            base_demand = WEIGHT_LISTINGS * (ALPHA_SELL_THROUGH * total_listings) + WEIGHT_STEAM * steam_10d
        else:
            base_demand = ALPHA_SELL_THROUGH * total_listings

        hist_series = history_data.get(name, {})
        ref_values = sorted(comp_prices.values())
        market_med = ref_values[len(ref_values) // 2]

        raw_grid = {
            round(market_med * 0.98, 2),
            round(market_med * 1.00, 2),
            round(market_med * 1.02, 2),
            round(agg.target_price * 1.03, 2),
            round(agg.target_price * 1.06, 2),
            round(agg.target_price * 1.10, 2),
        }

        grid = {
            price
            for price in raw_grid
            if price > agg.avg_buy_price
            and abs(price - agg.target_price) / agg.target_price >= 0.01
        }

        best_price = None
        best_new_profit = agg.expected_profit

        for test_price in sorted(grid):
            new_profit = _eval_expected_profit(
                qty=agg.quantity,
                total_cost=agg.total_cost,
                sell_price=test_price,
                base_demand=base_demand,
                history_series=hist_series,
            )
            if new_profit - best_new_profit >= 0.01:
                best_new_profit = new_profit
                best_price = test_price

        if best_price is None:
            continue

        gain = best_new_profit - agg.expected_profit
        change_pct = (best_price - agg.target_price) / agg.target_price
        comp_str = ", ".join(f"{k}: ${v:.2f}" for k, v in sorted(comp_prices.items(), key=lambda x: x[1]))

        if best_price > agg.target_price:
            if agg.target_price < market_med:
                direction = "Повышение (таргет ниже рынка)"
                rationale = (
                    f"Таргет (${agg.target_price:.2f}) ниже медианной цены на маркетплейсах (${market_med:.2f}). "
                    f"Повышение до ${best_price:.2f} ({change_pct:+.1%}) подтягивает цену к рынку и увеличивает маржу "
                    f"без заметной потери скорости продаж."
                )
            else:
                direction = "Повышение (запас по 30д истории)"
                rationale = (
                    f"Несмотря на более низкие текущие котировки кэш-площадок (медиана ${market_med:.2f}), "
                    f"30-дневная история цен держится выше таргета (${agg.target_price:.2f}). "
                    f"Повышение до ${best_price:.2f} ({change_pct:+.1%}) сохраняет высокую вероятность выкупа за 10 дней "
                    f"и увеличивает итоговую маржу."
                )
        else:
            direction = "Снижение (таргет выше рынка)"
            rationale = (
                f"Таргет (${agg.target_price:.2f}) выше актуальной рыночной медианы (${market_med:.2f}), "
                f"поэтому велик риск уйти в уценку -15%. Снижение до ${best_price:.2f} ({change_pct:+.1%}) "
                f"выравнивает цену с конкурентами и повышает вероятность продажи партии в срок."
            )

        candidates.append(
            CustomPriceCandidate(
                market_hash_name=name,
                quantity=agg.quantity,
                avg_buy_price=agg.avg_buy_price,
                current_target=agg.target_price,
                custom_price=best_price,
                price_change_pct=change_pct,
                direction=direction,
                competitor_prices_str=comp_str,
                current_profit=agg.expected_profit,
                new_profit=round(best_new_profit, 2),
                profit_gain=round(gain, 2),
                rationale=rationale,
            )
        )

    candidates.sort(key=lambda x: x.profit_gain, reverse=True)
    return candidates[:top_n]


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
        "Сценарий",
        "Цены конкурентов",
        "Прибыль по таргету",
        "Прибыль по своей цене",
        "Прирост прибыли",
        "Обоснование",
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
                c.direction,
                c.competitor_prices_str,
                f"{c.current_profit:.2f}",
                f"{c.new_profit:.2f}",
                f"{c.profit_gain:+.2f}",
                c.rationale,
            ])