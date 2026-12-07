from dataclasses import dataclass
from typing import Any

from scipy.stats import poisson

from config import (
    ALPHA_SELL_THROUGH,
    HISTORY_WINDOW_DAYS,
    PRICE_DIVISOR,
    TARGET_MARKUP,
    UNSOLD_DISCOUNT,
    WEIGHT_LISTINGS,
    WEIGHT_STEAM,
)


@dataclass
class SkinStats:
    market_hash_name: str
    best_source: str
    buy_price: float          # c_i (USD)
    target_price: float       # s_i = 1.05 * skinsback_price (USD)
    max_buy_qty: int          # count на лучшей площадке
    total_listings: int       # N_i по всем площадкам продажи
    steam_10d_vol: float | None  # V_i
    competitiveness: float    # C_i в [0, 1]
    lambda_demand: float      # итоговое lambda_i
    sell_probs: list[float]          # P(D_i >= k) для k = 1..max_buy_qty
    marginal_profits: list[float]    # Delta Pi_i(k)
    rois: list[float]                # Delta Pi_i(k) / c_i


def _to_float(val: Any) -> float | None:
    if val is None or val == "":
        return None
    try:
        return float(val)
    except (ValueError, TypeError):
        return None


def _extract_steam_10d(price_item: dict[str, Any], meta_item: dict[str, Any] | None) -> float | None:
    """Приводит исторический объём продаж Steam (30d / 7d / 90d) к горизонту 10 дней."""
    sources = [price_item]
    if meta_item:
        sources.append(meta_item)

    for src in sources:
        v30 = _to_float(src.get("steam_last_30d"))
        if v30 is not None and v30 >= 0:
            return v30 * (10.0 / 30.0)
        v7 = _to_float(src.get("steam_last_7d"))
        if v7 is not None and v7 >= 0:
            return v7 * (10.0 / 7.0)
        v90 = _to_float(src.get("steam_last_90d"))
        if v90 is not None and v90 >= 0:
            return v90 * (10.0 / 90.0)
    return None


def _calc_competitiveness(history_series: dict[str, Any], target_price: float) -> float:
    """Доля дней за последние 30 дней истории, когда рыночная цена была >= target_price."""
    if not history_series:
        return 0.0

    # Сортируем по ключу (timestamp/дата) и берём последние HISTORY_WINDOW_DAYS точек
    sorted_items = sorted(history_series.items(), key=lambda x: str(x[0]))[-HISTORY_WINDOW_DAYS:]
    prices = [float(p) for _, p in sorted_items if p is not None]
    if not prices:
        return 0.0

    competitive_days = sum(1 for p in prices if p >= target_price)
    return competitive_days / len(prices)


def build_skin_stats(
    prices_200: list[dict[str, Any]],
    history_200: dict[str, Any],
    metas_200: list[dict[str, Any]],
    skinsback_prices: dict[str, float],
) -> list[SkinStats]:
    """Рассчитывает параметры спроса Пуассона и маржинальную прибыль для оптимизатора."""
    metas_map = {m["market_hash_name"]: m for m in metas_200}
    history_data = history_200.get("data", {})
    results: list[SkinStats] = []

    for item in prices_200:
        name = item["market_hash_name"]
        sb_price = skinsback_prices.get(name)
        if sb_price is None or sb_price <= 0:
            continue

        target_price = sb_price * TARGET_MARKUP

        # Фильтруем только площадки продажи (исключаем *_buy ордера) и валидные цены
        valid_offers = []
        total_listings = 0
        for p in item.get("prices", []):
            provider = p.get("provider_key", "")
            raw_price = _to_float(p.get("price"))
            count = int(p.get("count") or 0)
            if provider.endswith("_buy") or raw_price is None or raw_price <= 0 or count <= 0:
                continue

            price_usd = raw_price / PRICE_DIVISOR
            total_listings += count
            valid_offers.append((price_usd, count, provider))

        if not valid_offers or total_listings == 0:
            continue

        # Лучшая площадка для закупки (минимальная цена)
        best_price, max_buy_qty, best_source = min(valid_offers, key=lambda x: x[0])

        # 1. Потенциальный объём спроса D_hat
        steam_10d = _extract_steam_10d(item, metas_map.get(name))
        if steam_10d is not None:
            d_hat = WEIGHT_LISTINGS * (ALPHA_SELL_THROUGH * total_listings) + WEIGHT_STEAM * steam_10d
        else:
            d_hat = ALPHA_SELL_THROUGH * total_listings

        # 2. Корректировка на конкурентоспособность цены C_i
        comp = _calc_competitiveness(history_data.get(name, {}), target_price)
        lambda_i = d_hat * comp
        if lambda_i <= 0:
            continue

        # 3. Распределение Пуассона и дельта прибыли по шагам k = 1..max_buy_qty
        # Обрезаем расчёт, как только Delta Pi_i(k) становится <= 0
        k_values = list(range(1, max_buy_qty + 1))
        raw_probs = poisson.sf([k - 1 for k in k_values], mu=lambda_i)

        sell_probs: list[float] = []
        marginal_profits: list[float] = []
        rois: list[float] = []

        unsold_salvage_ratio = 1.0 - UNSOLD_DISCOUNT  # 0.85
        for prob in raw_probs:
            sell_prob = float(prob)
            marginal_profit = (
                (target_price - unsold_salvage_ratio * best_price) * sell_prob
                - UNSOLD_DISCOUNT * best_price
            )
            if marginal_profit <= 0:
                break

            sell_probs.append(sell_prob)
            marginal_profits.append(marginal_profit)
            rois.append(marginal_profit / best_price)

        if not marginal_profits:
            continue

        results.append(
            SkinStats(
                market_hash_name=name,
                best_source=best_source,
                buy_price=best_price,
                target_price=target_price,
                max_buy_qty=len(marginal_profits),
                total_listings=total_listings,
                steam_10d_vol=steam_10d,
                competitiveness=comp,
                lambda_demand=lambda_i,
                sell_probs=sell_probs,
                marginal_profits=marginal_profits,
                rois=rois,
            )
        )

    return results