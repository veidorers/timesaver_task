import csv
import heapq
from dataclasses import dataclass
from pathlib import Path

from config import BUDGET_USD, RESULT_AGGREGATED_FILE, RESULT_DETAILED_FILE
from stats import SkinStats


@dataclass
class PortfolioItem:
    market_hash_name: str
    source: str
    buy_price: float
    quantity: int
    total_cost: float
    target_price: float
    expected_sell_share: float
    expected_profit: float


@dataclass
class AggregatedPortfolioItem:
    market_hash_name: str
    sources: str
    avg_buy_price: float
    quantity: int
    total_cost: float
    target_price: float
    expected_sell_share: float
    expected_profit: float


@dataclass
class PortfolioSummary:
    items: list[PortfolioItem]
    aggregated_items: list[AggregatedPortfolioItem]
    unique_skins_count: int
    total_spent: float
    remaining_budget: float
    total_items_qty: int
    total_target_revenue: float
    total_expected_profit: float
    expected_roi: float
    breakeven_sell_share: float


def optimize_portfolio(
    skin_stats: list[SkinStats],
    budget: float = BUDGET_USD,
) -> PortfolioSummary:
    """
    Жадный алгоритм выбора оптимального портфеля по максимизации ROI_i(k)
    с ограничением не более 1 экземпляра на площадку.
    """
    heap: list[tuple[float, int, int]] = []
    for idx, skin in enumerate(skin_stats):
        if skin.rois and skin.buy_prices[0] <= budget:
            heapq.heappush(heap, (-skin.rois[0], idx, 1))

    bought_qty: dict[int, int] = {}
    remaining_budget = budget

    while heap:
        neg_roi, idx, k = heapq.heappop(heap)
        skin = skin_stats[idx]
        price_k = skin.buy_prices[k - 1]

        if price_k > remaining_budget:
            continue

        bought_qty[idx] = k
        remaining_budget -= price_k

        if k < len(skin.rois) and skin.buy_prices[k] <= remaining_budget:
            heapq.heappush(heap, (-skin.rois[k], idx, k + 1))

    items: list[PortfolioItem] = []
    aggregated_items: list[AggregatedPortfolioItem] = []
    total_spent = 0.0
    total_target_revenue = 0.0
    total_expected_profit = 0.0
    total_items_qty = 0

    for idx, qty in bought_qty.items():
        skin = skin_stats[idx]

        # 1. Детализированные строки (1 строка = 1 площадка)
        for step in range(qty):
            buy_price = skin.buy_prices[step]
            sell_prob = skin.sell_probs[step]
            exp_profit = skin.marginal_profits[step]

            items.append(
                PortfolioItem(
                    market_hash_name=skin.market_hash_name,
                    source=skin.sources[step],
                    buy_price=round(buy_price, 4),
                    quantity=1,
                    total_cost=round(buy_price, 2),
                    target_price=round(skin.target_price, 4),
                    expected_sell_share=round(sell_prob, 4),
                    expected_profit=round(exp_profit, 2),
                )
            )

        # 2. Агрегированная строка по скину
        skin_cost = sum(skin.buy_prices[:qty])
        skin_exp_sold = sum(skin.sell_probs[:qty])
        skin_exp_profit = sum(skin.marginal_profits[:qty])

        aggregated_items.append(
            AggregatedPortfolioItem(
                market_hash_name=skin.market_hash_name,
                sources=", ".join(skin.sources[:qty]),
                avg_buy_price=round(skin_cost / qty, 4),
                quantity=qty,
                total_cost=round(skin_cost, 2),
                target_price=round(skin.target_price, 4),
                expected_sell_share=round(skin_exp_sold / qty, 4),
                expected_profit=round(skin_exp_profit, 2),
            )
        )

        total_spent += skin_cost
        total_target_revenue += skin.target_price * qty
        total_expected_profit += skin_exp_profit
        total_items_qty += qty

    items.sort(key=lambda x: x.expected_profit, reverse=True)
    aggregated_items.sort(key=lambda x: x.expected_profit, reverse=True)

    denom = total_target_revenue - 0.85 * total_spent
    breakeven_share = (0.15 * total_spent / denom) if denom > 0 else 0.0
    expected_roi = (total_expected_profit / total_spent) if total_spent > 0 else 0.0

    return PortfolioSummary(
        items=items,
        aggregated_items=aggregated_items,
        unique_skins_count=len(bought_qty),
        total_spent=round(total_spent, 2),
        remaining_budget=round(budget - total_spent, 2),
        total_items_qty=total_items_qty,
        total_target_revenue=round(total_target_revenue, 2),
        total_expected_profit=round(total_expected_profit, 2),
        expected_roi=round(expected_roi, 4),
        breakeven_sell_share=round(breakeven_share, 4),
    )


def _write_summary_footer(writer: csv.writer, summary: PortfolioSummary) -> None:
    writer.writerow([])
    writer.writerow([
        "ИТОГО",
        "",
        "",
        summary.total_items_qty,
        f"{summary.total_spent:.2f}",
        f"{summary.total_target_revenue:.2f}",
        "",
        f"{summary.total_expected_profit:.2f}",
    ])
    writer.writerow([
        "Доля продаж для выхода в ноль",
        f"{summary.breakeven_sell_share:.2%}",
    ])


def save_detailed_csv(
    summary: PortfolioSummary,
    filepath: Path = RESULT_DETAILED_FILE,
) -> None:
    """Сохраняет детализированную таблицу закупки (1 строка = 1 лот на площадке)."""
    filepath.parent.mkdir(parents=True, exist_ok=True)
    headers = [
        "Позиция",
        "Площадка",
        "Цена закупки",
        "Количество",
        "Сумма",
        "Таргет",
        "Доля продаж",
        "Ожидаемая прибыль",
    ]

    with filepath.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f, delimiter=";")
        writer.writerow(headers)

        for item in summary.items:
            writer.writerow([
                item.market_hash_name,
                item.source,
                f"{item.buy_price:.2f}",
                item.quantity,
                f"{item.total_cost:.2f}",
                f"{item.target_price:.2f}",
                f"{item.expected_sell_share:.2%}",
                f"{item.expected_profit:.2f}",
            ])

        _write_summary_footer(writer, summary)


def save_aggregated_csv(
    summary: PortfolioSummary,
    filepath: Path = RESULT_AGGREGATED_FILE,
) -> None:
    """Сохраняет агрегированную таблицу закупки (1 строка = 1 уникальный скин)."""
    filepath.parent.mkdir(parents=True, exist_ok=True)
    headers = [
        "Позиция",
        "Площадки",
        "Средняя цена закупки",
        "Количество",
        "Сумма",
        "Таргет",
        "Доля продаж",
        "Ожидаемая прибыль",
    ]

    with filepath.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f, delimiter=";")
        writer.writerow(headers)

        for item in summary.aggregated_items:
            writer.writerow([
                item.market_hash_name,
                item.sources,
                f"{item.avg_buy_price:.2f}",
                item.quantity,
                f"{item.total_cost:.2f}",
                f"{item.target_price:.2f}",
                f"{item.expected_sell_share:.2%}",
                f"{item.expected_profit:.2f}",
            ])

        _write_summary_footer(writer, summary)


def print_summary(summary: PortfolioSummary) -> None:
    """Выводит сводку портфеля в консоль."""
    print(
        f"Уникальных скинов: {summary.unique_skins_count} | "
        f"Строк (лотов) в закупке: {summary.total_items_qty}"
    )
    print(f"Потрачено: ${summary.total_spent:,.2f} | Остаток бюджета: ${summary.remaining_budget:,.2f}")
    print(f"Ожидаемая прибыль: ${summary.total_expected_profit:,.2f} (ROI: {summary.expected_roi:.2%})")
    print(f"Точка безубыточности по доле продаж: {summary.breakeven_sell_share:.2%}")