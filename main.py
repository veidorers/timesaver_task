from api import prepare_data
from custom_pricing import find_top_custom_prices, save_custom_prices_csv
from optimizer import (
    optimize_portfolio,
    print_summary,
    save_aggregated_csv,
    save_detailed_csv,
)
from stats import build_skin_stats


def main() -> None:
    prices_200, history_200, metas_200, skinsback_prices = prepare_data()
    skin_stats = build_skin_stats(prices_200, history_200, metas_200, skinsback_prices)
    summary = optimize_portfolio(skin_stats)

    save_detailed_csv(summary)
    save_aggregated_csv(summary)

    top_custom = find_top_custom_prices(summary, prices_200, history_200, metas_200, top_n=3)
    save_custom_prices_csv(top_custom)

    print_summary(summary)


if __name__ == "__main__":
    main()