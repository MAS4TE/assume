# SPDX-FileCopyrightText: ASSUME Developers
#
# SPDX-License-Identifier: AGPL-3.0-or-later

import json
import logging

from battery_utility_calculator import Storage

from assume.common.base import BaseUnit
from assume.common.forecasts import Forecaster
from assume.common.market_objects import Order, Orderbook

try:  # ElectricVehicle is only available in newer BUC versions
    from battery_utility_calculator import ElectricVehicle
except ImportError:  # pragma: no cover - depends on installed BUC version
    ElectricVehicle = None

logger = logging.getLogger(__name__)
EPS = 1e-4

# product_type of the battery market: storage rent, not energy (see MarketConfig in
# simulation.py); its price is a payment for the whole product duration
STORAGE_PRODUCT = "storage"

# static (non time series) parameters of a BUC ElectricVehicle that are
# exposed in as_dict() and in the market_open message to the AI agents
EV_STATIC_PARAMS = (
    "capacity_kwh",
    "max_charge_kw",
    "max_discharge_kw",
    "charge_efficiency",
    "discharge_efficiency",
    "initial_soc",
    "min_soc",
    "min_departure_soc",
    "public_charging_price",
)


def electric_vehicle_params(electric_vehicle) -> dict | None:
    """
    Return the static parameters of a BUC ``ElectricVehicle`` as a JSON
    serialisable dict, or None if there is no EV.

    The time series (``availability``, ``driving_consumption``) are left out on
    purpose, they are part of the forecaster of the unit.
    """
    if electric_vehicle is None:
        return None

    params = {"id": getattr(electric_vehicle, "id", None)}
    for name in EV_STATIC_PARAMS:
        params[name] = getattr(electric_vehicle, name, None)

    for key, value in params.items():
        if value is None:
            continue
        if key == "id":
            params[key] = value if isinstance(value, int | str) else str(value)
        else:
            params[key] = float(value)

    # V2H is only possible with a discharge power > 0
    params["v2h"] = bool(params["max_discharge_kw"] or 0)
    return params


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
        electric_vehicle: "ElectricVehicle | None" = None,
        model_context: list[str] | None = None,
        previous_bids: list[Order] | None = None,
        previous_accepted_bids: list[Order] | None = None,
        previous_clearing_prices: list[float] | None = None,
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
        # optional BUC ElectricVehicle of the household, modelled as flexible load
        # in the BUC (not as a seller of storage), None if the unit has no EV
        self.electric_vehicle = electric_vehicle
        self.model_context = model_context
        self.previous_bids = previous_bids
        self.previous_accepted_bids = previous_accepted_bids
        self.previous_clearing_prices = previous_clearing_prices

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
                # JSON string (like str() for the storage) so it can be written
                # to the units_meta table, None if the unit has no EV
                "electric_vehicle": (
                    json.dumps(electric_vehicle_params(self.electric_vehicle))
                    if self.electric_vehicle is not None
                    else None
                ),
                "model_context": self.model_context,
                "previous_bids": self.previous_bids,
                "previous_accepted_bids": self.previous_accepted_bids,
                "previous_clearing_prices": self.previous_clearing_prices,
            }
        )

        return unit_dict
