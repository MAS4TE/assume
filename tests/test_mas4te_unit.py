# SPDX-FileCopyrightText: MAS4TE Developers
#
# SPDX-License-Identifier: AGPL-3.0-or-later

import sys
from datetime import datetime, timedelta
from pathlib import Path
from types import SimpleNamespace

import pytest
from battery_utility_calculator import Storage

from assume.common.fast_pandas import FastIndex
from assume.common.forecasts import NaiveForecast

# import the packages like simulation.py does, which runs as script from mas4te/
sys.path.insert(0, str(Path(__file__).parent.parent / "mas4te"))
from units import STORAGE_PRODUCT, MAS4TEUnit  # noqa: E402

START = datetime(2023, 1, 1)
WEEK_START = datetime(2023, 1, 1, 12)
WEEK_END = WEEK_START + timedelta(days=7)


def _unit(freq="15min"):
    # 15 minutes like in simulation.py
    return MAS4TEUnit(
        id="B_01",
        unit_operator="op",
        technology="demand",
        bidding_strategies={},
        forecaster=NaiveForecast(
            index=FastIndex(START, START + timedelta(days=9), freq=freq), demand=0
        ),
        baseline_storage=Storage(id=0, c_rate=1, volume=0),
    )


def test_unit_meta():
    unit = MAS4TEUnit(
        id="S_01",
        unit_operator="op",
        technology="battery_storage",
        bidding_strategies={},
        forecaster=NaiveForecast(index=FastIndex(START, WEEK_END, freq="h")),
        baseline_storage=Storage(id=0, c_rate=1, volume=5),
    )
    unit_dict = unit.as_dict()
    # one numeric column per storage parameter, in the mas4te_meta table
    assert unit_dict["unit_type"] == "mas4te"
    assert unit_dict["storage_volume_kwh"] == 5.0
    assert unit_dict["storage_c_rate"] == 1.0
    assert unit_dict["storage_charge_efficiency"] == 0.98
    assert unit_dict["storage_discharge_efficiency"] == 0.98
    assert "baseline_storage" not in unit_dict


def _order(volume, price, start=WEEK_START, end=WEEK_END):
    return {
        "start_time": start,
        "end_time": end,
        "accepted_volume": volume,
        "accepted_price": price,
    }


def _cashflow(unit, product_type, start=WEEK_START, end=WEEK_END):
    return unit.outputs[f"{product_type}_cashflow"].loc[start : end - unit.index.freq]


def test_storage_rent_is_paid_once_per_product():
    buyer, seller = _unit(), _unit()
    # 5 kWh for one week at 0.1 per kWh and week: 0.5 in total
    buyer.calculate_cashflow(STORAGE_PRODUCT, [_order(-5, 0.1)])
    seller.calculate_cashflow(STORAGE_PRODUCT, [_order(5, 0.1)])

    assert _cashflow(buyer, STORAGE_PRODUCT).sum() == pytest.approx(-0.5)
    assert _cashflow(seller, STORAGE_PRODUCT).sum() == pytest.approx(0.5)
    # spread evenly over the 672 quarter hours of the product, nothing outside of it
    assert _cashflow(seller, STORAGE_PRODUCT) == pytest.approx([0.5 / 672] * 672)
    assert seller.outputs[f"{STORAGE_PRODUCT}_cashflow"].data.sum() == pytest.approx(
        0.5
    )


def test_storage_rent_of_several_trades_adds_up():
    seller = _unit()
    seller.calculate_cashflow(STORAGE_PRODUCT, [_order(5, 0.1), _order(2, 0.3)])
    assert _cashflow(seller, STORAGE_PRODUCT).sum() == pytest.approx(0.5 + 0.6)


def test_storage_rent_does_not_depend_on_the_index():
    hourly, quarter_hourly = _unit("h"), _unit("15min")
    for unit in (hourly, quarter_hourly):
        unit.calculate_cashflow(STORAGE_PRODUCT, [_order(5, 0.1)])
    assert _cashflow(hourly, STORAGE_PRODUCT).sum() == pytest.approx(0.5)
    assert _cashflow(quarter_hourly, STORAGE_PRODUCT).sum() == pytest.approx(0.5)


def test_energy_of_a_quarter_hour():
    unit = _unit()
    start = datetime(2023, 1, 2, 10, 15)
    end = start + timedelta(minutes=15)
    # buys 2 kW for 15 minutes at 0.3 per kWh: 0.5 kWh, 0.15 to pay
    unit.calculate_cashflow("energy", [_order(-2, 0.3, start, end)])
    assert _cashflow(unit, "energy", start, end).sum() == pytest.approx(-0.15)
    assert unit.outputs["energy_cashflow"].data.sum() == pytest.approx(-0.15)


@pytest.mark.parametrize("freq", ["h", "15min"])
def test_energy_of_an_hour(freq):
    unit = _unit(freq)
    start = datetime(2023, 1, 2, 10)
    end = start + timedelta(hours=1)
    # sells 2 kW for one hour at 0.3 per kWh, whatever the index
    unit.calculate_cashflow("energy", [_order(2, 0.3, start, end)])
    assert _cashflow(unit, "energy", start, end).sum() == pytest.approx(0.6)


def test_community_market_result_reaches_power():
    unit = _unit()
    start = datetime(2023, 1, 2, 10, 15)
    end = start + timedelta(minutes=15)
    unit.set_dispatch_plan(
        SimpleNamespace(product_type="energy"), [_order(-2, 0.3, start, end)]
    )
    # power of the unit (unit_dispatch) is read from outputs["energy"]
    power = unit.execute_current_dispatch(datetime(2023, 1, 2, 10), end)
    assert list(power) == [0, -2, 0]
