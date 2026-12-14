# A pick-and-place order, published on /order.
#   order_id : any text that identifies the order (empty = assigned automatically)
#   items    : item names from scene.yaml (e.g. "cola_can") or aliases
#              from config/aliases (e.g. "red can"); picked in this order
string order_id
string[] items
