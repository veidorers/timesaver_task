import csv
import heapq
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from config import BUDGET_USD, RESULT_TABLE_FILE
from stats import SkinStats


@dataclass
class PortfolioItem:
    market_hash_name: str
    source: str
    buy_price: float
    quantity: int
    total_cost: float
    target_price: float
    expected_sold_qty: float
    expected_sell_share: float
    expected_profit: float


@dataclass
class PortfolioSummary:
    items: list[PortfolioItem]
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
    Жадный алгоритм выбора оптимального портфеля скинов по максимизации ROI_i(k).
    """
    # Max-heap хранит кортежи: (-roi, skin_idx, k), где k — 1-based номер экземпляра
    heap: list[tuple[float, int, int]] = []
    for idx, skin in enumerate(skin_stats):
        if skin.rois and skin.buy_price <= budget:
            heapq.heappush(heap, (-skin.rois[0], idx, 1))

    bought_qty: dict[int, int] = {}
    remaining_budget = budget

    while heap:
        neg_roi, idx, k = heapq.heappop(heap)
        skin = skin_stats[idx]

        # Если текущий скин не помещается в остаток бюджета — пропускаем и пробуем более дешёвые
        if skin.buy_price > remaining_budget:
            continue

        bought_qty[idx] = k
        remaining_budget -= skin.buy_price

        # Добавляем следующий экземпляр (k + 1) этого же скина, если он есть и вписывается в бюджет
        if k < len(skin.rois) and skin.buy_price <= remaining_budget:
            heapq.heappush(heap, (-skin.rois[k], idx, k + 1))

    items: list[PortfolioItem] = []
    total_spent = 0.0
    total_target_revenue = 0.0
    total_expected_profit = 0.0
    total_items_qty = 0

    for idx, qty in bought_qty.items():
        skin = skin_stats[idx]
        cost = skin.buy_price * qty
        exp_sold = sum(skin.sell_probs[:qty])
        exp_profit = sum(skin.marginal_profits[:qty])
        sell_share = exp_sold / qty

        items.append(
            PortfolioItem(
                market_hash_name=skin.market_hash_name,
                source=skin.best_source,
                buy_price=round(skin.buy_price, 4),
                quantity=qty,
                total_cost=round(cost, 2),
                target_price=round(skin.target_price, 4),
                expected_sold_qty=round(exp_sold, 2),
                expected_sell_share=round(sell_share, 4),
                expected_profit=round(exp_profit, 2),
            )
        )

        total_spent += cost
        total_target_revenue += skin.target_price * qty
        total_expected_profit += exp_profit
        total_items_qty += qty

    # Сортируем итоговую таблицу по убыванию ожидаемой прибыли
    items.sort(key=lambda x: x.expected_profit, reverse=True)

    # Точка безубыточности (доля продаж p, при которой прибыль портфеля = 0):
    # p * R + 0.85 * (1 - p) * C = C  =>  p = 0.15 * C / (R - 0.85 * C)
    denom = total_target_revenue - 0.85 * total_spent
    breakeven_share = (0.15 * total_spent / denom) if denom > 0 else 0.0
    expected_roi = (total_expected_profit / total_spent) if total_spent > 0 else 0.0

    return PortfolioSummary(
        items=items,
        total_spent=round(total_spent, 2),
        remaining_budget=round(budget - total_spent, 2),
        total_items_qty=total_items_qty,
        total_target_revenue=round(total_target_revenue, 2),
        total_expected_profit=round(total_expected_profit, 2),
        expected_roi=round(expected_roi, 4),
        breakeven_sell_share=round(breakeven_share, 4),
    )


def save_portfolio_csv(
    summary: PortfolioSummary,
    filepath: Path = RESULT_TABLE_FILE,
) -> None:
    """Сохраняет таблицу закупки в CSV в формате, требуемом по ТЗ."""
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


def print_summary(summary: PortfolioSummary) -> None:
    """Выводит сводку портфеля в консоль."""
    print(f"Позиций в закупке: {len(summary.items)} (всего экземпляров: {summary.total_items_qty})")
    print(f"Потрачено: ${summary.total_spent:,.2f} | Остаток бюджета: ${summary.remaining_budget:,.2f}")
    print(f"Ожидаемая прибыль: ${summary.total_expected_profit:,.2f} (ROI: {summary.expected_roi:.2%})")
    print(f"Точка безубыточности по доле продаж: {summary.breakeven_sell_share:.2%}")