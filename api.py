import csv
import json
import os
import re
import warnings
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import requests
from dotenv import load_dotenv

from config import (
    API_BASE_URL,
    APP_ID,
    FETCH_META_FILE,
    HISTORY_200_FILE,
    HISTORY_DAYS,
    HISTORY_FILE,
    METAS_200_FILE,
    METAS_FILE,
    PRICES_200_FILE,
    PRICES_FILE,
    SKINSBACK_PRICES_FILE,
    TARGET_SKINS_FILE,
    FETCH_FROM_API
)

SOURCES = [
    "buff163",
    "youpin",
    "csfloat",
    "skinport",
    "dmarket",
    "buffmarket",
    "marketcsgo",
    "lisskins",
    "waxpeer",
    "bitskins",
    "skinbaron",
    "shadowpay",
    "c5game",
    "gamerpay",
    "whitemarket",
]

PHASE_RE = re.compile(
    r"^(.*?(?:Gamma Doppler|Doppler))\s+"
    r"(Phase\s+[1-4]|Ruby|Sapphire|Emerald|Black Pearl)\s+"
    r"(\([^)]+\))$"
)


def _save_json(data: Any, filepath: Path) -> None:
    filepath.parent.mkdir(parents=True, exist_ok=True)
    with filepath.open("w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def _load_json(filepath: Path) -> Any:
    if not filepath.exists():
        raise FileNotFoundError(f"Файл не найден: {filepath}")
    with filepath.open("r", encoding="utf-8") as f:
        return json.load(f)


def _fetch_endpoint(
    session: requests.Session,
    endpoint: str,
    params: dict[str, Any] | None = None,
) -> tuple[Any, str]:
    url = f"{API_BASE_URL}/{endpoint.lstrip('/')}"
    response = session.get(url, params=params, timeout=60)
    response.raise_for_status()
    fetched_at = datetime.now(timezone.utc).isoformat()
    return response.json(), fetched_at


def _check_mapping(target_set: set[str], mapped_keys: set[str], source_name: str) -> None:
    missing = sorted(target_set - mapped_keys)
    if missing:
        warnings.warn(
            f"[ALERT] В {source_name} не найдено {len(missing)} из {len(target_set)} скинов: {missing}",
            UserWarning,
            stacklevel=2,
        )


def to_api_format(name: str) -> str:
    """Приводит названия Doppler/Gamma Doppler к формату Pricempire API."""
    return PHASE_RE.sub(r"\1 \3 - \2", name.strip())


def load_target_skins(filepath: Path = TARGET_SKINS_FILE) -> list[str]:
    """Читает список целевых скинов и конвертирует их в формат API."""
    if not filepath.exists():
        raise FileNotFoundError(f"Файл со списком скинов не найден: {filepath}")

    with filepath.open("r", encoding="utf-8") as f:
        raw_skins = list(dict.fromkeys(line.strip() for line in f if line.strip()))

    return [to_api_format(skin) for skin in raw_skins]


def load_skinsback_prices(
    filepath: Path = SKINSBACK_PRICES_FILE,
    target_skins: list[str] | None = None,
) -> dict[str, float]:
    """
    Читает CSV с ценами Skinsback, приводит названия скинов к формату API,
    проверяет маппинг с целевым списком и возвращает словарь {market_hash_name: price_usd}.
    """
    if not filepath.exists():
        raise FileNotFoundError(f"Файл с ценами Skinsback не найден: {filepath}")

    if target_skins is None:
        target_skins = load_target_skins()
    target_set = set(target_skins)

    with filepath.open("r", encoding="utf-8-sig", newline="") as f:
        sample = f.read(2048)
        f.seek(0)
        try:
            dialect = csv.Sniffer().sniff(sample, delimiters=",\t;")
        except csv.Error:
            dialect = csv.excel

        reader = csv.DictReader(f, dialect=dialect)
        raw_prices: dict[str, float] = {}

        for row in reader:
            raw_name = (row.get("market_name") or "").strip()
            raw_price = (row.get("skinsback_price_usd") or "").strip()
            if not raw_name or not raw_price:
                continue

            api_name = to_api_format(raw_name)
            if api_name in target_set:
                raw_prices[api_name] = float(raw_price.replace(",", "."))

    _check_mapping(target_set, set(raw_prices.keys()), filepath.name)

    return {name: raw_prices[name] for name in target_skins if name in raw_prices}


def download_raw_data() -> None:
    """Скачивает сырые данные из Pricempire API и сохраняет их вместе с UTC-метками в data/raw/."""
    load_dotenv()
    token = os.getenv("PRICEMPIRE_API_TOKEN")
    if not token:
        raise ValueError("Не найден PRICEMPIRE_API_TOKEN в файле .env")

    session = requests.Session()
    session.headers.update({
        "Authorization": f"Bearer {token}",
        "Accept": "application/json",
    })

    fetch_log: dict[str, Any] = {}

    # 1. Items Prices Endpoint - текущие цены скинов и глубина предложения
    prices_params = {
        "sources": ",".join(SOURCES),
        "app_id": APP_ID,
        "avg": "true",
        "median": "true",
    }
    prices_data, fetch_log["items_prices"] = _fetch_endpoint(
        session, "/items/prices", params=prices_params
    )
    _save_json(prices_data, PRICES_FILE)

    # 2. Items Prices History Endpoint - средняя цена каждого скина за 180 дней
    to_date = datetime.now(timezone.utc).date()
    from_date = to_date - timedelta(days=HISTORY_DAYS)
    history_params = {
        "app_id": APP_ID,
        "provider_key": "buff163",
        "from_date": from_date.isoformat(),
        "to_date": to_date.isoformat(),
    }
    history_data, fetch_log["items_prices_history"] = _fetch_endpoint(
        session, "/items/prices/history", params=history_params
    )
    _save_json(history_data, HISTORY_FILE)

    # 3. Items Metadatas - метаданные скинов
    metas_data, fetch_log["items_metas"] = _fetch_endpoint(session, "/items/metas")
    _save_json(metas_data, METAS_FILE)

    # 4. Сохраняем лог со временем выгрузки каждого файла в UTC
    _save_json(fetch_log, FETCH_META_FILE)


def filter_and_save_datasets(
    target_skins: list[str] | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any], list[dict[str, Any]]]:
    """Фильтрует сырые JSON до 200 целевых скинов, проверяет маппинг и сохраняет в data/processed/."""
    if target_skins is None:
        target_skins = load_target_skins()
    target_set = set(target_skins)
    order_index = {name: idx for idx, name in enumerate(target_skins)}

    # 1. Items Prices
    prices_raw = _load_json(PRICES_FILE)
    prices_200 = sorted(
        [item for item in prices_raw if item.get("market_hash_name") in target_set],
        key=lambda x: order_index[x["market_hash_name"]],
    )
    _check_mapping(target_set, {x["market_hash_name"] for x in prices_200}, PRICES_FILE.name)
    _save_json(prices_200, PRICES_200_FILE)

    # 2. Items Prices History
    history_raw = _load_json(HISTORY_FILE)
    raw_data = history_raw.get("data", {})
    history_data_200 = {
        name: raw_data[name]
        for name in target_skins
        if name in raw_data
    }
    _check_mapping(target_set, set(history_data_200.keys()), HISTORY_FILE.name)
    history_200 = {
        "metadata": history_raw.get("metadata", {}),
        "data": history_data_200,
    }
    _save_json(history_200, HISTORY_200_FILE)

    # 3. Items Metadatas
    metas_raw = _load_json(METAS_FILE)
    metas_200 = sorted(
        [item for item in metas_raw if item.get("market_hash_name") in target_set],
        key=lambda x: order_index[x["market_hash_name"]],
    )
    _check_mapping(target_set, {x["market_hash_name"] for x in metas_200}, METAS_FILE.name)
    _save_json(metas_200, METAS_200_FILE)

    return prices_200, history_200, metas_200


def prepare_data(
    fetch_from_api: bool = FETCH_FROM_API,
) -> tuple[list[dict[str, Any]], dict[str, Any], list[dict[str, Any]], dict[str, float]]:
    """
    Полный цикл подготовки данных:
    1. При необходимости качает сырые JSON с API.
    2. Фильтрует и сохраняет *_200.json в data/processed/.
    3. Загружает и валидирует цены Skinsback.
    """
    if fetch_from_api:
        download_raw_data()

    target_skins = load_target_skins()
    prices_200, history_200, metas_200 = filter_and_save_datasets(target_skins)
    skinsback_prices = load_skinsback_prices(target_skins=target_skins)

    return prices_200, history_200, metas_200, skinsback_prices


if __name__ == "__main__":
    prepare_data(fetch_from_api=True)