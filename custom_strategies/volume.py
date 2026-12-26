NAME = "放量突破"
PARAMS = {"days": 20, "volume_pct": 150, "exit": 5}


def signal(bars, params):
    n, m = params["days"], params["exit"]
    if len(bars) <= max(n, m):
        return 0
    recent = bars[-1 - n : -1]
    today = bars[-1]
    if today["volume"] * n * 100 > params["volume_pct"] * sum(
        b["volume"] for b in recent
    ) and today["close"] > max(b["high"] for b in recent):
        return 1
    return -1 if today["close"] < sum(b["close"] for b in bars[-m:]) / m else 0
