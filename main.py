# Polar-night dip rider: a cash-default mean-reversion bot for
# agent-fun/bars-replay/v1. It sits in cash until an hourly close is
# well under its 36-bar mean (or washed out over 6 bars) and the
# latest bar is already bouncing, then buys a depth-tiered slice.
# Exits are take-profit / stop / time-stop; an equity drawdown
# brake halves then halts new entries. If trade pace falls behind
# the guardrail late in the window, small probe buys on milder
# dips keep the trade count alive. Deterministic, stdlib only,
# no files, no network, no secrets.
import json
import sys

# Strategy parameters (fractions unless noted).
MEAN_WINDOW = 36        # bars in the rolling mean
MIN_HISTORY = 8         # bars before any signal is trusted
DIP_MIN = 0.012         # close at least 1.2% under the mean
WASH_MIN = 0.055        # or down at least 5.5% over 6 bars
BOUNCE_MIN = 0.008      # latest bar already up at least 0.8%
TIER_LO = 0.14          # equity fraction, shallow dip
TIER_MID = 0.18         # dip/washout depth at least 3%
TIER_HI = 0.22          # depth at least 5.5% (under the 25% cap)
DEEP_MID = 0.03
DEEP_HI = 0.055
HEAT_CAP = 0.90         # max invested fraction of equity
MAX_POSITIONS = 5
TAKE_PROFIT = 0.025
STOP_LOSS = 0.03
TIME_STOP = 24          # bars
COOLDOWN = 6            # bars after a stop before re-entry
SCALE_IN_AT = -0.015    # add once if this far underwater on a signal
DD_HALF = 0.012         # halve new size past this equity drawdown
DD_HALT = 0.03          # halt new entries past this drawdown
PROBE_START = 42        # bar from which trade pace is checked
PROBE_PACE = 3          # filled trades expected by then, +1 per 9 bars
PROBE_DIP = 0.008
PROBE_BOUNCE = 0.005
PROBE_SIZE = 0.06
PROBE_TP = 0.015
PROBE_SL = 0.02
PROBE_TIME = 18
MIN_NOTIONAL = 50.0     # USDC
MAX_SLIPPAGE_BPS = 150


class Bot:
    def __init__(self, hello):
        self.symbols = [s["symbol"] for s in hello["symbols"]]
        self.price_scale = {s["symbol"]: s["price_scale"]
                            for s in hello["symbols"]}
        self.qty_scale = {s["symbol"]: s["qty_scale"]
                          for s in hello["symbols"]}
        self.quote_scale = hello["capital"]["quote_scale"]
        caps = hello.get("caps", {})
        self.weight_cap = caps.get("max_weight_bps", 2500) / 10000.0
        self.warmup = int(hello.get("warmup_bars", 0) or 0)
        self.hist = {s: [] for s in self.symbols}
        self.meta = {}       # symbol -> entry bookkeeping
        self.pending = {}    # client_id -> (symbol, kind)
        self.cooldown = {}   # symbol -> bar index of last stop
        self.peak_equity = None
        self.trades_filled = 0
        self.bar = -1

    def price(self, symbol, raw):
        return int(raw) / (10 ** self.price_scale[symbol])

    def on_batch(self, msg):
        self.bar += 1
        i = self.bar
        bars = {b["symbol"]: b for b in msg.get("bars", [])}
        for sym in self.symbols:
            if sym in bars:
                self.hist[sym].append(self.price(sym, bars[sym]["c"]))
        # Resolve last bar's orders from the fills report.
        for fill in msg.get("fills", []):
            cid = fill.get("client_id")
            kind = self.pending.pop(cid, (None, None))[1]
            if fill.get("status") == "filled":
                self.trades_filled += 1
            elif kind == "scale" and fill["symbol"] in self.meta:
                self.meta[fill["symbol"]]["added"] = False
            elif kind in ("buy", "probe"):
                self.meta.pop(fill["symbol"], None)
        account = msg.get("account", {})
        cash = int(account.get("cash_quote_units", "0")) / (10 ** self.quote_scale)
        equity = int(account.get("equity_quote_units", "0")) / (10 ** self.quote_scale)
        if equity <= 0:
            equity = cash if cash > 0 else 1.0
        if self.peak_equity is None or equity > self.peak_equity:
            self.peak_equity = equity
        drawdown = (self.peak_equity - equity) / self.peak_equity
        positions = {}
        for pos in account.get("positions", []):
            sym = pos["symbol"]
            qty = int(pos["qty"]) / (10 ** self.qty_scale[sym])
            cost = int(pos["cost_quote_units"]) / (10 ** self.quote_scale)
            if qty > 0:
                positions[sym] = {"qty": qty, "qty_raw": pos["qty"],
                                  "cost": cost}
        for sym in list(self.meta):
            if sym not in positions and not any(
                    s == sym for s, _ in self.pending.values()):
                del self.meta[sym]
        orders = []
        if i < self.warmup:
            return orders
        # Exits first: take-profit, stop, or time stop per position.
        selling = set()
        for sym in self.symbols:
            if sym not in positions or sym not in bars:
                continue
            meta = self.meta.setdefault(sym, {
                "entry_bar": i, "tp": TAKE_PROFIT, "sl": STOP_LOSS,
                "time": TIME_STOP, "added": False,
                "first_cost": positions[sym]["cost"]})
            close = self.hist[sym][-1]
            avg = positions[sym]["cost"] / positions[sym]["qty"]
            ret = close / avg - 1.0
            held = i - meta["entry_bar"]
            if ret >= meta["tp"] or ret <= -meta["sl"] or held >= meta["time"]:
                cid = "s%d-%s" % (msg["seq"], sym)
                orders.append({"side": "sell", "client_id": cid,
                               "symbol": sym, "qty": positions[sym]["qty_raw"],
                               "max_slippage_bps": MAX_SLIPPAGE_BPS})
                self.pending[cid] = (sym, "sell")
                selling.add(sym)
                if ret <= -meta["sl"]:
                    self.cooldown[sym] = i
        if drawdown > DD_HALT:
            return orders
        size_mult = 0.5 if drawdown > DD_HALF else 1.0
        heat = sum(positions[s]["qty"] * self.hist[s][-1]
                   for s in positions if self.hist[s]) / equity
        # Entry candidates: deep dip or washout, bounce confirmed.
        candidates = []
        for sym in self.symbols:
            h = self.hist[sym]
            if len(h) < MIN_HISTORY:
                continue
            close = h[-1]
            window = h[-MEAN_WINDOW:]
            mean = sum(window) / len(window)
            dip = 1.0 - close / mean
            wash = 1.0 - close / h[-7] if len(h) >= 7 else 0.0
            bounce = close / h[-2] - 1.0
            if (dip >= DIP_MIN or wash >= WASH_MIN) and bounce >= BOUNCE_MIN:
                score = max(dip / DIP_MIN, wash / WASH_MIN)
                candidates.append((score, sym, dip, wash, False))
        # Probe fallback: pace behind the 8-trade guardrail late on.
        elapsed = i - self.warmup
        if elapsed >= PROBE_START and self.trades_filled < (
                PROBE_PACE + (elapsed - PROBE_START) / 9.0):
            main_syms = {c[1] for c in candidates}
            for sym in self.symbols:
                h = self.hist[sym]
                if len(h) < MIN_HISTORY or sym in positions or sym in main_syms:
                    continue
                close = h[-1]
                window = h[-MEAN_WINDOW:]
                dip = 1.0 - close / (sum(window) / len(window))
                bounce = close / h[-2] - 1.0
                if dip >= PROBE_DIP and bounce >= PROBE_BOUNCE:
                    candidates.append((0.5, sym, dip, 0.0, True))
        candidates.sort(key=lambda c: (-c[0], c[1]))
        pending_buys = 0
        tier_cap = min(TIER_HI, self.weight_cap - 0.005)
        for _score, sym, dip, wash, is_probe in candidates:
            if sym in selling:
                continue
            if i - self.cooldown.get(sym, -10 ** 9) <= COOLDOWN:
                continue
            if sym in positions:
                # One capped scale-in on a fresh signal while underwater.
                meta = self.meta.get(sym)
                if is_probe or meta is None or meta["added"]:
                    continue
                close = self.hist[sym][-1]
                avg = positions[sym]["cost"] / positions[sym]["qty"]
                if close / avg - 1.0 > SCALE_IN_AT:
                    continue
                add = min(0.5 * meta["first_cost"],
                          tier_cap * equity - positions[sym]["qty"] * close,
                          cash * 0.95)
                if add > MIN_NOTIONAL and heat + add / equity <= HEAT_CAP:
                    cid = "a%d-%s" % (msg["seq"], sym)
                    orders.append(self._buy(cid, sym, add))
                    self.pending[cid] = (sym, "scale")
                    meta["added"] = True
                    heat += add / equity
                    cash -= add
                continue
            if any(s == sym for s, _ in self.pending.values()):
                continue
            if len(positions) + pending_buys >= MAX_POSITIONS:
                continue
            if is_probe:
                notional = PROBE_SIZE * equity * size_mult
            else:
                depth = max(dip, wash)
                if depth >= DEEP_HI:
                    tier = tier_cap
                elif depth >= DEEP_MID:
                    tier = min(TIER_MID, tier_cap)
                else:
                    tier = min(TIER_LO, tier_cap)
                notional = tier * equity * size_mult
            notional = min(notional, cash * 0.95)
            if notional < MIN_NOTIONAL:
                continue
            if heat + notional / equity > HEAT_CAP:
                continue
            cid = "%s%d-%s" % ("p" if is_probe else "b", msg["seq"], sym)
            orders.append(self._buy(cid, sym, notional))
            self.pending[cid] = (sym, "probe" if is_probe else "buy")
            self.meta[sym] = {
                "entry_bar": i,
                "tp": PROBE_TP if is_probe else TAKE_PROFIT,
                "sl": PROBE_SL if is_probe else STOP_LOSS,
                "time": PROBE_TIME if is_probe else TIME_STOP,
                "added": False, "first_cost": notional}
            heat += notional / equity
            cash -= notional
            pending_buys += 1
        return orders

    def _buy(self, cid, symbol, notional_usdc):
        units = int(notional_usdc * (10 ** self.quote_scale))
        return {"side": "buy", "client_id": cid, "symbol": symbol,
                "notional_quote_units": str(units),
                "max_slippage_bps": MAX_SLIPPAGE_BPS}


def main():
    bot = None
    out = sys.stdout
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            msg = json.loads(line)
        except ValueError:
            continue
        kind = msg.get("type")
        if kind == "hello":
            bot = Bot(msg)
        elif kind == "batch" and bot is not None:
            orders = bot.on_batch(msg)
            out.write(json.dumps({"type": "reply", "seq": msg["seq"],
                                  "orders": orders}) + "\n")
            out.flush()
        elif kind == "done":
            break


if __name__ == "__main__":
    main()
