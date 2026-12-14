# Progress and result of an order, published on /order_status.
uint8 RECEIVED=0
uint8 LOCATING=1
uint8 PICKING=2
uint8 PLACING=3
uint8 ITEM_DONE=4
uint8 ITEM_FAILED=5
uint8 ORDER_DONE=6
uint8 ORDER_FAILED=7

builtin_interfaces/Time stamp
string order_id
string item          # empty for whole-order states
uint8 state
string message       # human-readable detail, e.g. "unknown item 'pizza'"
uint32 items_done
uint32 items_total
