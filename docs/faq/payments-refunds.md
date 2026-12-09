# Payments and Refunds

### What payment methods do you accept?
We accept {{payment.modes|join}}. UPI works with any UPI app (Google Pay, PhonePe, Paytm, BHIM and others).

### Is Cash on Delivery (COD) available?
Yes, for orders up to {{payment.cod.max_order_value|money}}. A COD fee of {{payment.cod.fee|money}} is added
to the order. For orders above {{payment.cod.max_order_value|money}}, please pay by UPI, card or net banking.

### Is it safe to pay by card?
Yes. Card payments are processed by a secure payment gateway. {{store.name}} never stores your full card
number: we keep only the last 4 digits so you can recognise the card on your order. ShopBot will NEVER ask
for your full card number, CVV, OTP, UPI PIN or passwords - never share them in chat.

### How long do refunds take?
Refunds go back to the original payment method:
- UPI: {{refunds.UPI}}
- Card: {{refunds.Card}}
- Net Banking: {{refunds.NetBanking}}
- Cash on Delivery: {{refunds.COD}}

### Money was deducted but my order was not placed. What should I do?
Don't worry - if a payment fails after money is deducted, the bank automatically reverses it within
5-7 business days. If it has not come back after 7 days, contact our support team with the transaction
reference and we will help.

### Can I change the payment method after placing an order?
No. To pay differently, cancel the order (allowed until it is packed) and place a new one.

### Do you offer EMI or pay later?
Not at the moment. You can use your card's own EMI facility if your bank offers it.

### Can I get a GST invoice?
Yes. An invoice is emailed when your order is shipped. For a GST invoice with your company details,
contact our support team before the order is shipped.

### Are prices inclusive of taxes?
Yes. All prices shown are in Indian Rupees ({{store.currency_symbol}}) and include GST. Shipping and COD
fees, if any, are shown separately before you confirm.
