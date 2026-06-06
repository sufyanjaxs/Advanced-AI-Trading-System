from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np


@dataclass
class RiskLimits:
    pass


@dataclass
class PositionLimits:
    max_position_size: float = 100000.0
    max_position_pct: float = 0.10
    max_leverage: float = 2.0
    min_cash_requirement: float = 0.0

    def check_position(
        self, position_value: float, portfolio_value: float
    ) -> Tuple[bool, Optional[str]]:
        if position_value > self.max_position_size:
            return False, f"Position size {position_value:.2f} exceeds max {self.max_position_size:.2f}"
        pos_pct = position_value / portfolio_value if portfolio_value > 0 else 0
        if pos_pct > self.max_position_pct:
            return False, f"Position {pos_pct:.1%} exceeds max {self.max_position_pct:.1%} of portfolio"
        return True, None


@dataclass
class ExposureLimits:
    max_gross_exposure: float = 200000.0
    max_net_exposure: float = 100000.0
    max_sector_exposure_pct: float = 0.30
    sector_limits: Dict[str, float] = field(default_factory=dict)

    def check_exposure(
        self,
        gross_exposure: float,
        net_exposure: float,
        sector_exposures: Optional[Dict[str, float]] = None,
    ) -> List[str]:
        violations = []
        if gross_exposure > self.max_gross_exposure:
            violations.append(
                f"Gross exposure {gross_exposure:.2f} exceeds limit {self.max_gross_exposure:.2f}"
            )
        if abs(net_exposure) > self.max_net_exposure:
            violations.append(
                f"Net exposure {net_exposure:.2f} exceeds limit {self.max_net_exposure:.2f}"
            )
        if sector_exposures:
            for sector, exposure in sector_exposures.items():
                limit = self.sector_limits.get(
                    sector, self.max_sector_exposure_pct
                )
                if exposure > limit:
                    violations.append(
                        f"Sector {sector} exposure {exposure:.1%} exceeds limit {limit:.1%}"
                    )
        return violations


@dataclass
class LeverageLimits:
    max_leverage: float = 2.0
    max_leverage_notional: float = 500000.0
    margin_call_threshold: float = 0.8
    liquidation_threshold: float = 0.95

    def check_leverage(
        self, current_leverage: float, notional: float
    ) -> Tuple[bool, Optional[str]]:
        if current_leverage > self.max_leverage:
            return False, f"Leverage {current_leverage:.2f}x exceeds max {self.max_leverage:.2f}x"
        if notional > self.max_leverage_notional:
            return False, f"Notional {notional:.2f} exceeds max {self.max_leverage_notional:.2f}"
        return True, None

    def margin_call_pct(self, current_leverage: float) -> float:
        return current_leverage / self.max_leverage


@dataclass
class ConcentrationLimits:
    max_asset_pct: float = 0.20
    max_sector_pct: float = 0.30
    max_currency_pct: float = 0.40

    def check_concentration(
        self,
        asset_pcts: Dict[str, float],
        sector_pcts: Optional[Dict[str, float]] = None,
    ) -> List[str]:
        violations = []
        for asset, pct in asset_pcts.items():
            if pct > self.max_asset_pct:
                violations.append(
                    f"Asset {asset} concentration {pct:.1%} exceeds limit {self.max_asset_pct:.1%}"
                )
        if sector_pcts:
            for sector, pct in sector_pcts.items():
                if pct > self.max_sector_pct:
                    violations.append(
                        f"Sector {sector} concentration {pct:.1%} exceeds limit {self.max_sector_pct:.1%}"
                    )
        return violations
