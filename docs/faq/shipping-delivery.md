# Shipping and Delivery

### Where do you deliver?
{{store.name}} delivers across India. Delivery time depends on your city: metro cities are fastest,
then tier-2 cities, then the rest of India.

### How long does delivery take?
Delivery times are counted in business days from the day you order (Monday to Saturday; couriers do
not deliver on Sundays):
- Metro cities ({{shipping.metro_cities|join}}): {{shipping.delivery_days.metro|range}} business days
- Tier-2 cities ({{shipping.tier2_cities|join}}): {{shipping.delivery_days.tier2|range}} business days
- All other locations: {{shipping.delivery_days.other|range}} business days
Your exact delivery window is shown before you confirm the order and in your order details.

### How much does shipping cost?
Standard shipping is free on orders of {{shipping.free_shipping_threshold|money}} or more. Below that, a
shipping fee of {{shipping.standard_fee|money}} applies.

### Do you offer express or same-day delivery?
Express delivery is available in metro cities only. It costs {{shipping.express_fee|money}} and delivers
in {{shipping.express_days}} business day. Same-day delivery is not available yet.

### How can I track my order?
Once your order is shipped you get a courier name and tracking number. Ask ShopBot "Where is my order?"
with your order ID (for example SB10001) and the email or phone number used for the order to see the
live status, timeline and expected delivery date.

### What do the order statuses mean?
Orders move through these stages: {{order_statuses.flow|join}}. "Out for Delivery" means it will reach you
today. Other statuses you may see: {{order_statuses.other|join}}.

### My order is late. What should I do?
If your order has passed its latest expected delivery date, ShopBot will tell you it is running late and
it is prioritised with the courier. If it is more than 2 days late, ask to talk to our support team and
we will raise it with the courier for you.

### Can I change my delivery address after ordering?
The address can be changed only before the order is shipped. Contact our support team as soon as
possible with your order ID. After shipping, the address cannot be changed; you can refuse the delivery
and place a new order instead.

### What happens if I am not at home during delivery?
The courier will try to deliver up to 3 times and will call the phone number on the order. If delivery
fails, the order returns to us and a refund is processed (for prepaid orders) after it reaches our
warehouse.

### Do you ship outside India?
No. At the moment we deliver only to addresses within India.
