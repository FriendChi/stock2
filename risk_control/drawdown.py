class DrawdownBreaker:
    def __init__(self, dd_config):
        dd_config = dict(dd_config or {})
        self.enabled = bool(dd_config.get("enabled", True))
        self.max_drawdown_threshold = float(dd_config.get("max_drawdown_threshold", -0.10))
        self.recovery_drawdown_threshold = float(dd_config.get("recovery_drawdown_threshold", -0.05))
        self.cooldown_days = int(dd_config.get("cooldown_days", 5))
        self.breaker_position_cap = float(dd_config.get("breaker_position_cap", 0.0))
        self.peak_equity = None
        self.is_triggered = False
        self.cooldown_remaining = 0
        self.trigger_count = 0
        self.breaker_active_days = 0

    def update(self, current_equity):
        if not self.enabled:
            return False
        current_equity = float(current_equity)
        if self.peak_equity is None or current_equity > self.peak_equity:
            self.peak_equity = current_equity
        if self.peak_equity <= 0.0:
            return self.is_triggered
        drawdown = current_equity / self.peak_equity - 1.0
        if not self.is_triggered:
            if drawdown <= self.max_drawdown_threshold:
                self.is_triggered = True
                self.cooldown_remaining = self.cooldown_days
                self.trigger_count += 1
        else:
            if self.cooldown_remaining > 0:
                self.cooldown_remaining -= 1
            if self.cooldown_remaining <= 0 and drawdown >= self.recovery_drawdown_threshold:
                self.is_triggered = False
        return self.is_triggered

    def apply_position_cap(self, target_position):
        target_position = float(target_position)
        if not self.enabled or not self.is_triggered:
            return target_position
        self.breaker_active_days += 1
        return min(target_position, self.breaker_position_cap)

    def get_summary(self):
        return {
            "trigger_count": int(self.trigger_count),
            "breaker_active_days": int(self.breaker_active_days),
        }
