"""Shared ClickHouse connection."""
import os

import clickhouse_connect
from dotenv import load_dotenv


def get_client():
    load_dotenv()

    host = os.environ["CLICKHOUSE_HOST"]
    host = host.replace("https://", "")
    host = host.split(":")[0]

    return clickhouse_connect.get_client(
        host=host,
        username=os.environ["CLICKHOUSE_USER"],
        password=os.environ["CLICKHOUSE_PASSWORD"],
        secure=True,
    )