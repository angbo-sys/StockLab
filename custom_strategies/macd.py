NAME = "MACD 动量"
PARAMS = {"fast": 12, "slow": 26, "signal": 9}


def signal(bars, params):
    f, s, n = params["fast"], params["slow"], params["signal"]
    if f >= s:
        raise ValueError("快线周期必须小于慢线")
    if len(bars) < s + n:
        return 0
    fast = slow = bars[0]["close"]
    dea = 0
    for b in bars[1:]:
        fast += 2 * (b["close"] - fast) / (f + 1)
        slow += 2 * (b["close"] - slow) / (s + 1)
        dea += 2 * (fast - slow - dea) / (n + 1)
    return 1 if fast - slow > dea else -1
