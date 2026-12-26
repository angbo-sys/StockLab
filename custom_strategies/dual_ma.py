NAME = "双均线趋势"
PARAMS = {"fast": 5, "slow": 20}


def signal(bars, params):
    fast, slow = params["fast"], params["slow"]
    if fast >= slow:
        raise ValueError("短均线必须小于长均线")
    if len(bars) < slow:
        return 0
    prices = [b["close"] for b in bars[-slow:]]
    return 1 if sum(prices[-fast:]) / fast > sum(prices) / slow else -1
