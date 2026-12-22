from datetime import datetime, timedelta

from benchmark.data import require


def scenario_clock(stage1: dict, days: int) -> str:
    clocks = stage1["profile"].get("sandbox_clocks", {})
    start = datetime.fromisoformat(min(clocks.values(), default="2024-05-15 09:00:00"))
    return (start + timedelta(days=days)).isoformat(sep=" ", timespec="seconds")


def validate_clocks(stage1: dict, learning: list[dict], terminals: list[dict]) -> None:
    require(all(row["scenario_clock"] == scenario_clock(stage1, index) for index, row in enumerate(learning)),
            "learning scenario_clock must follow the assigned chronological schedule")
    require(all(row["scenario_clock"] == scenario_clock(stage1, len(learning)) for row in terminals),
            "terminal scenario_clock must be later than every learning session")
