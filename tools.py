"""Store tools: the real functions GPT can ask the agent to run.

Responsibility: pure business logic + input validation. No LLM code here.
Each tool returns a Python dict; the agent layer converts it for the LLM.
"""
from __future__ import annotations

from datetime import date, datetime
from typing import Any, Optional

import config
import database
from database import DataError

RETURN_WINDOW_DAYS = 30  # European store policy: 30 days to return


# ---------------------------------------------------------------------------
# Product tools
# ---------------------------------------------------------------------------
def search_products(query: str) -> dict[str, Any]:
    """Search products by name, id, category or attributes (case-insensitive)."""
    if not isinstance(query, str) or not query.strip():
        return {"success": False, "error": "Search query must be a non-empty string."}
    query = query.strip().lower()
    try:
        products = database.load_json(config.PRODUCTS_FILE)
    except DataError as exc:
        return {"success": False, "error": str(exc)}

    tokens = [t for t in query.replace(",", " ").split() if t]
    results = []
    for product in products:
        haystack = " ".join(
            filter(None, [
                str(product.get("id", "")),
                str(product.get("name", "")),
                str(product.get("category", "")),
                " ".join(str(f) for f in product.get("features", [])),
            ])
        ).lower()
        # every word of the query must appear somewhere in the product text
        if tokens and all(t in haystack for t in tokens):
            results.append(product)

    if not results:
        return {"success": True, "count": 0, "results": [],
                "message": "No products matched the search."}
    return {"success": True, "count": len(results), "results": results}


def check_stock(product_id: str) -> dict[str, Any]:
    """Return stock and sizes for one product id (e.g. 'NW-SH-001')."""
    if not isinstance(product_id, str) or not product_id.strip():
        return {"success": False, "error": "product_id must be a non-empty string."}
    product_id = product_id.strip().upper()
    try:
        products = database.load_json(config.PRODUCTS_FILE)
    except DataError as exc:
        return {"success": False, "error": str(exc)}

    for product in products:
        if str(product.get("id", "")).upper() == product_id:
            return {
                "success": True,
                "product_id": product.get("id"),
                "name": product.get("name"),
                "price_eur": product.get("price_eur"),
                "stock": product.get("stock", 0),
                "sizes": product.get("sizes", []),
            }
    return {"success": False, "error": f"Product {product_id} not found."}


# ---------------------------------------------------------------------------
# Order tools
# ---------------------------------------------------------------------------
def track_order(order_id: str) -> dict[str, Any]:
    """Return the status, items and dates of an order (e.g. 'ORD-2024-001')."""
    if not isinstance(order_id, str) or not order_id.strip():
        return {"success": False, "error": "order_id must be a non-empty string."}
    order_id = order_id.strip().upper()
    try:
        orders = database.load_json(config.ORDERS_FILE)
    except DataError as exc:
        return {"success": False, "error": str(exc)}

    for order in orders:
        if str(order.get("order_id", "")).upper() == order_id:
            return {
                "success": True,
                "order_id": order.get("order_id"),
                "status": order.get("status"),
                "items": order.get("items", []),
                "total_eur": order.get("total_eur"),
                "ordered_at": order.get("ordered_at"),
                "delivered_at": order.get("delivered_at"),
            }
    return {"success": False, "error": f"Order {order_id} not found."}


# ---------------------------------------------------------------------------
# Return tools (strict validation in CODE, not only in the prompt)
# ---------------------------------------------------------------------------
def _find_order(orders: list[dict], order_id: str) -> Optional[dict]:
    for order in orders:
        if str(order.get("order_id", "")).upper() == order_id.upper():
            return order
    return None


def _find_item(order: dict, product_id: str) -> Optional[dict]:
    for item in order.get("items", []):
        if str(item.get("product_id", "")).upper() == product_id.upper():
            return item
    return None


def validate_return(order_id: str, product_id: str, reason: str) -> dict[str, Any]:
    """Check ALL business rules for a return WITHOUT writing anything.
    Returns {'valid': True, 'summary': ...} or {'valid': False, 'reason': ...}.
    The agent shows the summary to the customer and asks for confirmation."""
    if not isinstance(order_id, str) or not order_id.strip():
        return {"valid": False, "reason": "Order id is required."}
    if not isinstance(product_id, str) or not product_id.strip():
        return {"valid": False, "reason": "Product id is required."}
    if not isinstance(reason, str) or not reason.strip():
        return {"valid": False, "reason": "A return reason is required."}

    try:
        orders = database.load_json(config.ORDERS_FILE)
        returns = database.load_json(config.RETURNS_FILE)
    except DataError as exc:
        return {"valid": False, "reason": str(exc)}

    order = _find_order(orders, order_id.strip())
    if order is None:
        return {"valid": False, "reason": f"Order {order_id.strip()} was not found."}

    if str(order.get("status", "")).lower() != "delivered":
        return {"valid": False,
                "reason": f"Order {order['order_id']} is not delivered yet "
                          f"(current status: {order.get('status')}). "
                          "Returns are only possible for delivered orders."}

    item = _find_item(order, product_id.strip())
    if item is None:
        return {"valid": False,
                "reason": f"Product {product_id.strip()} is not part of order "
                          f"{order['order_id']}."}

    # Return window check (30 days after delivery)
    delivered_raw = order.get("delivered_at")
    if delivered_raw:
        try:
            delivered = datetime.strptime(str(delivered_raw), "%Y-%m-%d").date()
            deadline = delivered.toordinal() + RETURN_WINDOW_DAYS
            if date.today().toordinal() > deadline:
                return {"valid": False,
                        "reason": "The 30-day return window has expired "
                                  f"(delivered on {delivered_raw})."}
        except ValueError:
            return {"valid": False, "reason": "Order delivery date is invalid in our system."}

    # Duplicate request check
    for existing in returns:
        if (str(existing.get("order_id", "")).upper() == order["order_id"].upper()
                and str(existing.get("product_id", "")).upper() == product_id.strip().upper()
                and str(existing.get("status", "")).lower() in ("received", "in_review", "approved")):
            return {"valid": False,
                    "reason": "A return request for this product already exists "
                              f"({existing.get('return_id')})."}

    return {
        "valid": True,
        "summary": {
            "order_id": order["order_id"],
            "product_id": item["product_id"],
            "product_name": item.get("name", "Unknown product"),
            "reason": reason.strip(),
            "return_window_days": RETURN_WINDOW_DAYS,
        },
    }


def create_return_request(order_id: str, product_id: str, reason: str,
                          confirmed: bool = False) -> dict[str, Any]:
    """Create a return request. Refuses to write anything unless
    confirmed=True — the customer must have explicitly confirmed first."""
    if not confirmed:
        return {"success": False,
                "error": "Return request was NOT created: the customer has not "
                         "explicitly confirmed. Show a summary and ask for confirmation."}

    check = validate_return(order_id, product_id, reason)
    if not check.get("valid"):
        return {"success": False, "error": check.get("reason", "Return is not possible.")}

    summary = check["summary"]
    try:
        returns = database.load_json(config.RETURNS_FILE)
    except DataError as exc:
        return {"success": False, "error": str(exc)}

    return_id = database.next_id([r.get("return_id", "") for r in returns], "RET")
    new_return = {
        "return_id": return_id,
        "order_id": summary["order_id"],
        "product_id": summary["product_id"],
        "product_name": summary["product_name"],
        "reason": summary["reason"],
        "status": "received",
        "created_at": date.today().isoformat(),
    }
    returns.append(new_return)
    try:
        database.save_json(config.RETURNS_FILE, returns)
    except DataError as exc:
        return {"success": False, "error": str(exc)}

    return {
        "success": True,
        "return_id": return_id,
        "message": (f"Return request {return_id} created for "
                    f"{summary['product_name']} from order {summary['order_id']}."),
        "summary": summary,
    }


# ---------------------------------------------------------------------------
# Tool registry (the ONLY tools the agent is allowed to execute)
# ---------------------------------------------------------------------------
TOOL_FUNCTIONS = {
    "search_products": search_products,
    "check_stock": check_stock,
    "track_order": track_order,
    "validate_return": validate_return,
    "create_return_request": create_return_request,
}


def run_tool(name: str, arguments: dict[str, Any]) -> dict[str, Any]:
    """Execute a whitelisted tool with validated arguments.
    Unknown tools and bad arguments return an error dict, never raise."""
    func = TOOL_FUNCTIONS.get(name)
    if func is None:
        return {"success": False, "error": f"Unknown tool: {name}"}
    if not isinstance(arguments, dict):
        return {"success": False, "error": "Tool arguments must be a JSON object."}
    try:
        result = func(**arguments)
    except TypeError as exc:
        return {"success": False, "error": f"Invalid arguments for {name}: {exc}"}
    except Exception as exc:  # never let a tool crash the agent loop
        return {"success": False, "error": f"Tool {name} failed: {exc}"}
    if not isinstance(result, dict):
        return {"success": False, "error": f"Tool {name} returned an unexpected result."}
    return result
