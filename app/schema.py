"""Column layout of every sheet in data/store.xlsx."""

TABLES: dict[str, list[str]] = {
    # One row per variant (product + size). A "product" groups its sizes by product_id.
    "Products": ["sku", "product_id", "name", "category", "gender", "color", "size",
                 "price", "mrp", "stock", "tags", "description"],
    "Customers": ["customer_id", "name", "email", "phone", "city", "address", "pincode",
                  "preferred_language", "created_at"],
    "Cart": ["session_id", "sku", "product_id", "name", "size", "color", "qty", "unit_price",
             "added_at"],
    "Orders": ["order_id", "customer_email", "customer_name", "phone", "city", "address",
               "pincode", "zone", "items_summary", "item_count", "subtotal", "shipping_fee",
               "cod_fee", "total", "payment_mode", "card_last4", "express", "status",
               "order_date", "expected_delivery_from", "expected_delivery_to", "shipped_date",
               "delivered_date", "courier", "tracking_number", "cancel_reason", "refund_status",
               "updated_at"],
    "OrderItems": ["order_id", "sku", "product_id", "name", "category", "size", "color", "qty",
                   "unit_price", "line_total", "returnable", "return_status", "return_reason",
                   "exchange_size"],
    "Tickets": ["ticket_id", "created_at", "session_id", "customer_email", "customer_name",
                "order_id", "category", "priority", "message", "status", "channel",
                "assigned_to", "resolution", "updated_at"],
}
