"""
MCP Server: Inventory Manager
=============================
A small business inventory assistant exposing local stock tools to AI agents.
Built with FastMCP and backed by a local JSON file.
"""

import json
import os
import sys
from datetime import datetime
from pathlib import Path

from mcp.server.fastmcp import FastMCP

mcp = FastMCP("InventoryManager")

DATA_DIR = Path(__file__).parent.parent / "data"
DATA_FILE = DATA_DIR / "inventory.json"


def ensure_inventory_file() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    if not DATA_FILE.exists():
        DATA_FILE.write_text("[]", encoding="utf-8")


def load_inventory() -> list[dict]:
    ensure_inventory_file()
    try:
        return json.loads(DATA_FILE.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError("Inventory file is corrupted") from exc


def save_inventory(items: list[dict]) -> None:
    DATA_FILE.write_text(json.dumps(items, indent=2), encoding="utf-8")


def find_item(items: list[dict], name: str) -> tuple[int, dict] | tuple[None, None]:
    normalized = name.strip().lower()
    for index, item in enumerate(items):
        if item["name"].strip().lower() == normalized:
            return index, item
    return None, None


def now_iso() -> str:
    return datetime.now().isoformat()


@mcp.tool()
def add_item(name: str, quantity: int, unit: str, reorder_threshold: int) -> dict:
    """Add a new inventory item to the local stock file.

    Args:
        name: Item name.
        quantity: Initial stock quantity.
        unit: Unit of measure (e.g. units, pcs, kg).
        reorder_threshold: Quantity below which the item is considered low stock.

    Returns:
        The newly created inventory item.

    Raises:
        ValueError: If the item already exists or invalid values are provided.
    """
    if quantity < 0:
        raise ValueError("quantity must be zero or positive")
    if reorder_threshold < 0:
        raise ValueError("reorder_threshold must be zero or positive")

    items = load_inventory()
    _, existing = find_item(items, name)
    if existing is not None:
        raise ValueError(f"Item '{name}' already exists. Use update_stock instead.")

    item = {
        "name": name.strip(),
        "quantity": int(quantity),
        "unit": unit.strip(),
        "reorder_threshold": int(reorder_threshold),
        "last_updated": now_iso(),
    }
    items.append(item)
    save_inventory(items)
    return item


@mcp.tool()
def update_stock(name: str, quantity_change: int) -> dict:
    """Update stock for an existing inventory item.

    Args:
        name: Item name.
        quantity_change: Positive to add stock, negative to reduce stock.

    Returns:
        The updated inventory item.

    Raises:
        FileNotFoundError: If the item does not exist.
    """
    items = load_inventory()
    index, item = find_item(items, name)
    if item is None:
        raise FileNotFoundError(f"Item '{name}' not found in inventory")

    item["quantity"] = int(item["quantity"] + quantity_change)
    item["last_updated"] = now_iso()
    items[index] = item
    save_inventory(items)
    return item


@mcp.tool()
def list_low_stock() -> list[dict]:
    """List inventory items below their reorder threshold.

    Returns:
        A list of low-stock item dictionaries.
    """
    items = load_inventory()
    low_items = []
    for item in items:
        if item["quantity"] < item["reorder_threshold"]:
            low_items.append({
                "name": item["name"],
                "quantity": item["quantity"],
                "unit": item["unit"],
                "reorder_threshold": item["reorder_threshold"],
                "last_updated": item["last_updated"],
                "reorder_amount": item["reorder_threshold"] - item["quantity"],
            })
    return low_items


@mcp.tool()
def inventory_report() -> dict:
    """Return a full inventory summary with totals and item details.

    Returns:
        A dictionary containing total item count, total units by unit, and the item list.
    """
    items = load_inventory()
    totals_by_unit = {}
    for item in items:
        unit = item["unit"]
        totals_by_unit[unit] = totals_by_unit.get(unit, 0) + item["quantity"]

    return {
        "total_items": len(items),
        "total_units_by_unit": totals_by_unit,
        "items": items,
    }


if __name__ == "__main__":
    print("Starting Inventory MCP Server...", file=sys.stderr, flush=True)
    mcp.run(transport="stdio")
