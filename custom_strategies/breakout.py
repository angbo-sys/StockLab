NAME = "海龟通道突破（简化）"
PARAMS = {"entry": 20, "exit": 10}


def signal(bars, params):
    entry, exit_days = params["entry"], params["exit"]
    if len(bars) <= max(entry, exit_days):
        return 0
    if bars[-1]["close"] > max(b["high"] for b in bars[-1 - entry : -1]):
        return 1
    if bars[-1]["close"] < min(b["low"] for b in bars[-1 - exit_days : -1]):
        return -1
    return 0
