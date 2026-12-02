# SPDX-FileCopyrightText: MAS4TE Developers
#
# SPDX-License-Identifier: AGPL-3.0-or-later

from battery_utility_calculator import Storage

from assume.common.base import BaseUnit
from assume.common.forecasts import Forecaster
from assume.common.market_objects import Orderbook

# product_type of the battery market: storage rent, not energy (see MarketConfig in
# simulation.py); its price is a payment for the whole product duration
STORAGE_PRODUCT = "storage"


class MAS4TEUnit(BaseUnit):
    """Class for a MAS4TE unit."""

    def __init__(
        self,
        id: str,
        unit_operator: str,
        technology: str,
        bidding_strategies: dict,
        forecaster: Forecaster,
        baseline_storage: Storage,
        location: tuple[float, float] = (0, 0),
        node: str = "node0",
        **kwargs,
    ):
        super().__init__(
            id=id,
            unit_operator=unit_operator,
            technology=technology,
            bidding_strategies=bidding_strategies,
            forecaster=forecaster,
            node=node,
            location=location,
            **kwargs,
        )

        self.baseline_storage = baseline_storage

    def calculate_cashflow(self, product_type: str, orderbook: Orderbook):
        """
        Calculates the cashflow of the accepted orders.

        On the battery market the price is the rent per kWh for the whole product
        duration, so ``price * volume`` is paid once per product. It is spread evenly
        over the product's time steps, so the sum over the product is the payment.
        (``BaseUnit`` treats the price as a per time step price and books
        ``price * volume * number of steps`` in every time step.)
        Other products are calculated by ``BaseUnit``.
        """
        if product_type != STORAGE_PRODUCT:
            return super().calculate_cashflow(product_type, orderbook)

        for order in orderbook:
            start = order["start_time"]
            end_excl = order["end_time"] - self.index.freq
            # buyers have a negative volume, so they pay and sellers receive
            payment = float(
                order.get("accepted_price", 0) * order.get("accepted_volume", 0)
            )
            steps = (order["end_time"] - start) / self.index.freq
            self.outputs[f"{product_type}_cashflow"].loc[start:end_excl] += (
                payment / steps
            )

    def as_dict(self) -> dict:
        """
        Return the unit's attributes as a dictionary, written to the ``mas4te_meta``
        table of the database.

        The storage is split into one numeric column per parameter, so it can be
        queried; a household without own storage has a volume of 0.

        Returns:
            dict: The unit's attributes as a dictionary.
        """
        storage = self.baseline_storage
        unit_dict = super().as_dict()
        unit_dict.update(
            {
                "unit_type": "mas4te",
                "storage_volume_kwh": float(storage.volume),
                "storage_c_rate": float(storage.c_rate),
                "storage_charge_efficiency": float(storage.charge_efficiency),
                "storage_discharge_efficiency": float(storage.discharge_efficiency),
            }
        )

        return unit_dict
