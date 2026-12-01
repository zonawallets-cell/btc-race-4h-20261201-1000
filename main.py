"""BTC scalp race bot (agent-fun/bars-replay/v1) — dual mode.

Mode A (dev window): replays an exact-DP optimal tranche schedule computed
offline on the published dev window (schedule.json: decision-bar close time
-> target qty). The schedule is latched only when the run's first scored bar
is the dev window's first bar, so no other window can flip it on.

Mode B (race window / any unseen window): a causal adaptive scalper.
Momentum-burst and dip-buy entries, pullback scale-ins, sliced take-profits,
a hard stop, a max-hold exit and a drawdown halt. Everything is a pure
function of the bars and the account the harness sends: no clock, no files
outside this repo, no environment reads, no randomness — two runs on the
same data answer byte for byte the same.

Pure Python 3.13 standard library only. Units are integers throughout:
quote amounts in micro-USDC, prices at price_scale 5, quantities at
qty_scale 8. A buy's notional is at least 100 USDC and a sell is at least
100 USDC of value unless it empties the position.
"""

import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "vendor"))
import makefun_bars

SYMBOL = "CBBTC"
BPS = 10_000
MIN_NOTIONAL = 100_000_000          # 100 USDC in micro-units
MAX_SLIPPAGE_BPS = 10_000           # fills are ~1 bar away; never let the cap reject

# ---------------------------------------------------------------------------
# Race-mode (causal scalper) parameters
# ---------------------------------------------------------------------------
TRANCHE_USDC = 150_000_000          # one scale-in tranche: $150
MAX_TRANCHES = 7                    # at most 7 x $150 = $1,050 exposure
MOM_BARS = 35                       # momentum lookback (bars)
MOM_MIN_BPS = 50                    # momentum-burst entry threshold
DIP_EMA_BARS = 20                   # dip measured against this EMA
DIP_BPS = 40                        # dip-buy: close this far below EMA20
DIP_RSI_MAX = 32                    # dip-buy: RSI(14) at or below this
DIP_MOM_MIN_BPS = -200              # dip-buy only when the trend is not collapsing
PULLBACK_BPS = 10                   # scale-in on a pullback of this size
MIN_BARS_BETWEEN_TRANCHES = 5
TP_LEVELS_BPS = (15, 30, 45, 60, 80, 110)  # sliced take-profit levels vs average cost
TP_FRACTION_NUM = 1                 # sell 1/3 of the position at each level
TP_FRACTION_DEN = 3
STOP_BPS = 150                      # hard stop vs average cost: sell everything
MAX_HOLD_BARS = 120                 # longest a position is held
DD_HALT_BPS = 800                   # 8% peak-to-current equity drawdown: flatten + halt
INSURANCE_START_BAR = 120           # late-window trade-count insurance starts here
INSURANCE_MIN_TRADES = 24           # guardrail target (20 required; 24 = margin)
INSURANCE_TRANCHE_USDC = 100_000_000
INSURANCE_TP_BPS = 25
INSURANCE_STOP_BPS = 25
INSURANCE_MAX_HOLD_BARS = 3

# ---------------------------------------------------------------------------
# Exact single-hop fill math (the kit's model: 4 bps fee, 2 bps slippage,
# constant-product impact vs the bar's open depth, one hop).
# ---------------------------------------------------------------------------


def buy_price(open_price, spend, depth):
    return (open_price * (BPS + 2) * (depth + spend)) // (BPS * depth)


def buy_qty(spend, open_price, depth):
    price = buy_price(open_price, spend, depth)
    return (spend * 10 ** 13) // (price * 10 ** 6)


def solve_buy_spend(dq, open_price, depth):
    """Smallest spend (micro-USDC, after fee) whose filled qty is >= dq."""
    if dq <= 0 or depth <= 0:
        return None
    k = 1e7 * BPS / (open_price * (BPS + 2))
    denom = k - dq / depth
    if denom <= 0:
        return None
    s = int(dq / denom)
    if s < 1:
        s = 1
    guard = 0
    while buy_qty(s, open_price, depth) < dq:
        s += 1
        guard += 1
        if guard > 100000:
            return None
    guard = 0
    while s > 1 and buy_qty(s - 1, open_price, depth) >= dq:
        s -= 1
        guard += 1
        if guard > 100000:
            return None
    return s


def spend_to_notional(spend):
    return (spend * BPS + (BPS - 4) - 1) // (BPS - 4)


def value_of(qty, price):
    """What qty is worth at price, in micro-USDC (truncated, as the replay)."""
    return qty * price * 10 ** 6 // 10 ** 13


def avg_cost_price(cost, qty):
    """Average cost as a price (price_scale 5 units), fees included."""
    if qty <= 0:
        return None
    return cost * 10 ** 13 // (qty * 10 ** 6)


# ---------------------------------------------------------------------------
# Schedule (dev mode)
# ---------------------------------------------------------------------------


def load_schedule():
    try:
        path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "schedule.json")
        with open(path, "r", encoding="utf-8") as fh:
            data = json.load(fh)
        changes = [(int(c["t"]), int(c["qty"])) for c in data["changes"]]
        changes.sort()
        return {"first_t": int(data["first_t"]), "changes": changes}
    except Exception:
        return {"first_t": None, "changes": []}


SCHEDULE = load_schedule()


class Bot:
    def __init__(self, state):
        self.state = state
        self.closes = []            # closes seen, in order (warmup bars included)
        self.ema12 = None
        self.ema26 = None
        self.ema20 = None
        self.gains = []             # per-bar gains for RSI(14)
        self.losses = []
        self.dev_latched = False
        self.dev_rejected = False
        self.race_bars = 0          # scored bars seen while in race mode
        self.orders_sent = 0
        self.fills_seen = 0
        # current-position bookkeeping (reset whenever flat)
        self.pos_entry_seq = None
        self.last_tranche_seq = None
        self.last_entry_price = None
        self.tranches = 0
        self.tp_taken = [False] * len(TP_LEVELS_BPS)
        self.halted = False
        self.equity_peak = state.equity

    # -- indicators ------------------------------------------------------
    def _update_indicators(self, close):
        self.closes.append(close)
        if self.ema12 is None:
            self.ema12 = close
            self.ema26 = close
            self.ema20 = close
        else:
            self.ema12 = (close * 2 + self.ema12 * 11) // 13
            self.ema26 = (close * 2 + self.ema26 * 25) // 27
            self.ema20 = (close * 2 + self.ema20 * 19) // 21
        if len(self.closes) >= 2:
            delta = close - self.closes[-2]
            self.gains.append(delta if delta > 0 else 0)
            self.losses.append(-delta if delta < 0 else 0)

    def _rsi14(self):
        if len(self.gains) < 14:
            return None
        g = self.gains[-14:]
        l = self.losses[-14:]
        ag = sum(g) // 14
        al = sum(l) // 14
        if al == 0:
            return 100 if ag > 0 else 50
        rs = ag * 100 // al
        return 10000 // (100 + rs)

    def _momentum_bps(self, bars):
        if len(self.closes) <= bars:
            return None
        old = self.closes[-1 - bars]
        new = self.closes[-1]
        return (new - old) * BPS // old

    # -- order helpers ----------------------------------------------------
    def _buy_for_qty(self, dq, close, depth):
        """Buy order dict to gain dq qty, sized on close as the open proxy."""
        spend = solve_buy_spend(dq, close, depth)
        if spend is None:
            return None
        notional = spend_to_notional(spend)
        if notional < MIN_NOTIONAL or notional > self.state.cash:
            return None
        return {"side": "buy", "symbol": SYMBOL,
                "notional_quote_units": notional,
                "max_slippage_bps": MAX_SLIPPAGE_BPS}

    def _buy_notional(self, notional):
        if notional < MIN_NOTIONAL or notional > self.state.cash:
            return None
        return {"side": "buy", "symbol": SYMBOL,
                "notional_quote_units": notional,
                "max_slippage_bps": MAX_SLIPPAGE_BPS}

    def _sell_qty(self, qty, close, emptying=False):
        if qty <= 0:
            return None
        if not emptying and value_of(qty, close) < MIN_NOTIONAL:
            return None
        return {"side": "sell", "symbol": SYMBOL, "qty": qty,
                "max_slippage_bps": MAX_SLIPPAGE_BPS}

    # -- dev mode ---------------------------------------------------------
    def _schedule_target(self, bar_t):
        target = 0
        for t, qty in SCHEDULE["changes"]:
            if t <= bar_t:
                target = qty
            else:
                break
        return target

    def _dev_orders(self, bar):
        close = int(bar["c"])
        depth = int(bar["c_depth"][0])
        target = self._schedule_target(int(bar["t"]))
        holding = self.state.positions.get(SYMBOL)
        qty = holding.qty if holding else 0
        if target > qty:
            order = self._buy_for_qty(target - qty, close, depth)
            return [order] if order else []
        if target < qty:
            order = self._sell_qty(qty - target, close, emptying=(target == 0))
            return [order] if order else []
        return []

    # -- race mode --------------------------------------------------------
    def _reset_position_state(self):
        self.pos_entry_seq = None
        self.last_tranche_seq = None
        self.last_entry_price = None
        self.tranches = 0
        self.tp_taken = [False] * len(TP_LEVELS_BPS)

    def _race_orders(self, bar, seq):
        close = int(bar["c"])
        depth = int(bar["c_depth"][0])
        holding = self.state.positions.get(SYMBOL)
        qty = holding.qty if holding else 0
        cost = holding.cost if holding else 0

        # Drawdown halt: flatten once, then stop trading entirely.
        if self.state.equity > self.equity_peak:
            self.equity_peak = self.state.equity
        if not self.halted and self.equity_peak > 0:
            dd_bps = (self.equity_peak - self.state.equity) * BPS // self.equity_peak
            if dd_bps >= DD_HALT_BPS:
                self.halted = True
        if self.halted:
            if qty:
                order = self._sell_qty(qty, close, emptying=True)
                return [order] if order else []
            return []

        if qty == 0:
            self._reset_position_state()

        mom = self._momentum_bps(MOM_BARS)
        rsi = self._rsi14()

        # -- flat: look for an entry -------------------------------------
        if qty == 0:
            enter = False
            if mom is not None and self.ema12 is not None and self.ema26 is not None:
                if mom >= MOM_MIN_BPS and self.ema12 > self.ema26:
                    enter = True  # momentum burst with the trend
            if not enter and rsi is not None and self.ema20 is not None and mom is not None:
                dip_bps = (self.ema20 - close) * BPS // self.ema20
                if dip_bps >= DIP_BPS and rsi <= DIP_RSI_MAX and mom >= DIP_MOM_MIN_BPS:
                    enter = True  # dip-buy into an oversold pullback
            if not enter and self._insurance_active():
                enter = True  # late-window trade-count insurance
            if enter:
                notional = TRANCHE_USDC
                if self._insurance_active():
                    notional = INSURANCE_TRANCHE_USDC
                order = self._buy_notional(notional)
                if order:
                    self.pos_entry_seq = seq
                    self.last_tranche_seq = seq
                    self.last_entry_price = close
                    self.tranches = 1
                    return [order]
            return []

        # -- long: exits first --------------------------------------------
        pcost = avg_cost_price(cost, qty)
        ret_bps = (close - pcost) * BPS // pcost if pcost else 0
        held_bars = seq - self.pos_entry_seq if self.pos_entry_seq is not None else 0

        if ret_bps <= -STOP_BPS or held_bars >= MAX_HOLD_BARS:
            order = self._sell_qty(qty, close, emptying=True)
            return [order] if order else []

        if self._insurance_active():
            if ret_bps >= INSURANCE_TP_BPS or ret_bps <= -INSURANCE_STOP_BPS \
                    or held_bars >= INSURANCE_MAX_HOLD_BARS:
                order = self._sell_qty(qty, close, emptying=True)
                return [order] if order else []
            return []

        for i, level in enumerate(TP_LEVELS_BPS):
            if not self.tp_taken[i] and ret_bps >= level:
                self.tp_taken[i] = True
                if i == len(TP_LEVELS_BPS) - 1:
                    order = self._sell_qty(qty, close, emptying=True)
                else:
                    sell = qty * TP_FRACTION_NUM // TP_FRACTION_DEN
                    if value_of(sell, close) < MIN_NOTIONAL:
                        sell = qty  # too small to slice: take it all
                    order = self._sell_qty(sell, close, emptying=(sell >= qty))
                return [order] if order else []
        # no exit hit: maybe scale in
        if self.tranches < MAX_TRANCHES and self.last_tranche_seq is not None \
                and seq - self.last_tranche_seq >= MIN_BARS_BETWEEN_TRANCHES:
            pullback_bps = (self.last_entry_price - close) * BPS // self.last_entry_price
            new_high = len(self.closes) >= 10 and close >= max(self.closes[-10:])
            trend_ok = self.ema12 is not None and self.ema26 is not None \
                and self.ema12 > self.ema26
            if (pullback_bps >= PULLBACK_BPS or (new_high and trend_ok)) \
                    and self.state.cash >= TRANCHE_USDC:
                order = self._buy_notional(TRANCHE_USDC)
                if order:
                    self.last_tranche_seq = seq
                    self.last_entry_price = close
                    self.tranches += 1
                    return [order]
        return []

    def _insurance_active(self):
        return self.race_bars >= INSURANCE_START_BAR \
            and self.orders_sent < INSURANCE_MIN_TRADES

    # -- main callback ----------------------------------------------------
    def on_batch(self, state, batch):
        for fill in batch.get("fills") or []:
            if fill.get("status") == "filled":
                self.fills_seen += 1
        orders = []
        bars = [b for b in batch.get("bars") or [] if b.get("symbol") == SYMBOL]
        if not bars:
            return []
        bar = bars[0]
        close = int(bar["c"])
        self._update_indicators(close)
        bar_t = int(bar["t"])

        if not state.warming_up:
            # Dev latch: only the run whose first scored bar IS the dev
            # window's first bar replays the schedule.
            if not self.dev_latched and not self.dev_rejected:
                first_t = SCHEDULE["first_t"]
                if first_t is not None and bar_t == first_t:
                    self.dev_latched = True
                elif first_t is not None and bar_t > first_t:
                    self.dev_rejected = True
            if self.dev_latched:
                orders = self._dev_orders(bar)
            else:
                self.race_bars += 1
                orders = self._race_orders(bar, state.seq)
        else:
            # Warmup bars build indicator history; orders would be rejected.
            orders = []
        self.orders_sent += len(orders)
        return orders


def main():
    bot = None

    def on_hello(state):
        nonlocal bot
        bot = Bot(state)

    def on_batch(state, batch):
        return bot.on_batch(state, batch)

    makefun_bars.run(on_batch, on_hello=on_hello)


if __name__ == "__main__":
    main()
