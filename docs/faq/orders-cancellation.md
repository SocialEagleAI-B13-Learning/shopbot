# Orders and Cancellation

### How do I place an order?
Just chat with ShopBot: tell it what you are looking for (for example "black t-shirt size L"), add items
to your cart and share your delivery details. ShopBot shows a summary with the total and asks you to
confirm before the order is placed.

### Is there a minimum order value?
Yes, the minimum order value is {{limits.min_order_value|money}}.

### How many items can I order at once?
You can order up to {{limits.max_qty_per_item}} pieces of the same item and up to
{{limits.max_items_per_order}} items in one order.

### Can I cancel my order?
Yes, free of charge, while the order status is Placed, Confirmed or {{cancellation.allowed_until_status}}.
Once it is shipped it can no longer be cancelled: {{cancellation.after_shipping|lower}}.

### How do I cancel?
Tell ShopBot "cancel my order" with the order ID and the email or phone number used for the order.
ShopBot will ask you to confirm before cancelling.

### What happens to my money when I cancel?
For prepaid orders a full refund starts immediately (see refund timelines in Payments and Refunds). For
Cash on Delivery orders no payment was taken, so nothing needs to be refunded.

### Why do you ask for my email or phone number to see an order?
To protect your privacy. Order details are shown only when the email or phone number matches the one
used for the order.

### Can I add items to an order I already placed?
No. Please place a new order for the additional items. If both orders are going to the same address they
may arrive together.

### Why can't I find my order ID?
Order IDs start with {{order_id.prefix}} followed by numbers (for example {{order_id.prefix}}10001). You can find it
in your confirmation email, or ask ShopBot to list your orders using your email address.
