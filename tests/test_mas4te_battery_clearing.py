# SPDX-FileCopyrightText: MAS4TE Developers
#
# SPDX-License-Identifier: AGPL-3.0-or-later

import json
import sys
import uuid
from datetime import datetime, timedelta
from pathlib import Path
from types import SimpleNamespace

import pyomo.environ as pyo
import pytest
from dateutil import rrule as rr

from assume.common.market_objects import MarketConfig, MarketProduct

# import the package like simulation.py does, which runs as script from mas4te/
sys.path.insert(0, str(Path(__file__).parent.parent / "mas4te"))
from clearing import battery_market_clearing as module  # noqa: E402
from clearing.battery_market_clearing import BatteryClearing, calculate_meta  # noqa: E402


def _get_available_solver():
    # Prefer open/local LP solvers first. Gurobi can appear "available" but fail at
    # runtime due to missing/blocked license token access in sandboxed runs.
    for solver_name in ("highs", "appsi_highs", "glpk", "cbc", "gurobi"):
        try:
            if pyo.SolverFactory(solver_name).available(False):
                return solver_name
        except Exception:
            continue
    return None


SOLVER_NAME = _get_available_solver()


class IntegrationBatteryClearing(BatteryClearing):
    def solve_model(self, model: pyo.ConcreteModel, solver: str = "highs") -> None:
        if SOLVER_NAME is None:
            pytest.skip(
                "No supported LP solver available (highs/appsi_highs/glpk/cbc)."
            )
        super().solve_model(model, solver=SOLVER_NAME)


def _make_role(
    allowed_c_rates=(0.5, 1.0),
    *,
    locations=None,
    exclusive_link_field="exclusive_id",
):
    param_dict = {"allowed_c_rates": list(allowed_c_rates)}
    if locations is not None:
        param_dict["locations"] = list(locations)
    if exclusive_link_field is not None:
        param_dict["exclusive_link_field"] = exclusive_link_field
    # weekly battery market as in mas4te/simulation.py
    marketconfig = MarketConfig(
        market_id="BatteryMarket",
        opening_hours=rr.rrule(
            rr.WEEKLY, dtstart=datetime(2026, 1, 1), until=datetime(2026, 3, 1)
        ),
        opening_duration=timedelta(hours=1),
        market_mechanism="battery_clearing",
        market_products=[
            MarketProduct(
                duration=timedelta(hours=24 * 7),
                count=1,
                first_delivery=timedelta(hours=12),
            )
        ],
        additional_fields=["c_rate", "blockchain_address"],
        param_dict=param_dict,
    )
    return IntegrationBatteryClearing(marketconfig)


def test_calculate_meta_with_weighted_average():
    start = datetime(2026, 1, 1, 10, 0)
    end = start + timedelta(hours=2)
    product = (start, end, None)
    accepted_supply_orders = [
        {"accepted_volume": 2, "accepted_price": 10},
        {"accepted_volume": 4, "accepted_price": 16},
    ]
    accepted_demand_orders = [
        {"accepted_volume": -3, "accepted_price": 20},
        {"accepted_volume": -3, "accepted_price": 22},
    ]

    meta = calculate_meta(accepted_supply_orders, accepted_demand_orders, product)

    assert meta["supply_volume"] == 6
    assert meta["demand_volume"] == 6
    assert meta["supply_volume_energy"] == 12
    assert meta["demand_volume_energy"] == 12
    assert meta["price"] == pytest.approx((2 * 10 + 4 * 16) / 6)
    assert meta["min_price"] == 10
    assert meta["max_price"] == 16


def test_calculate_meta_without_supply_orders_defaults_to_zero_price():
    start = datetime(2026, 1, 1, 10, 0)
    end = start + timedelta(hours=1)
    product = (start, end, None)

    meta = calculate_meta([], [], product)

    assert meta["supply_volume"] == 0
    assert meta["demand_volume"] == 0
    assert meta["price"] == 0
    assert meta["min_price"] == 0
    assert meta["max_price"] == 0


def test_validate_orderbook_rejects_disallowed_c_rate():
    role = _make_role(allowed_c_rates=(0.5, 1.0))

    with pytest.raises(ValueError, match="is not in"):
        role.validate_orderbook([{"c_rate": 2.0}], agent_addr="agent")


def test_validate_orderbook_accepts_allowed_c_rates():
    role = _make_role(allowed_c_rates=(0.5, 1.0))
    # complete orders, ASSUME's own validation runs afterwards
    start, end = datetime(2026, 1, 1, 12), datetime(2026, 1, 8, 12)
    orderbook = [
        {
            "bid_id": "S_1",
            "start_time": start,
            "end_time": end,
            "volume": 1,
            "price": 0.1,
            "c_rate": 0.5,
            "blockchain_address": "0xA",
        },
        {
            "bid_id": "B_1",
            "start_time": start,
            "end_time": end,
            "volume": -1,
            "price": 0.2,
            "c_rate": 1.0,
            "blockchain_address": "0xB",
        },
    ]

    role.validate_orderbook(orderbook, agent_addr="agent")


@pytest.mark.parametrize("address", [None, "", "   ", 123])
def test_validate_orderbook_rejects_missing_blockchain_address(address):
    role = _make_role()
    order = {"bid_id": "s1", "c_rate": 1.0}
    if address is not None:
        order["blockchain_address"] = address

    with pytest.raises(ValueError, match="blockchain_address"):
        role.validate_orderbook([order], agent_addr="agent")


def test_blockchain_address_is_required_field():
    assert "blockchain_address" in BatteryClearing.required_fields


def test_validate_orderbook_rejects_node_outside_configured_locations():
    role = _make_role(locations=("A", "B"))
    with pytest.raises(ValueError, match="allowed locations"):
        role.validate_orderbook(
            [{"c_rate": 1.0, "location": "C", "blockchain_address": "0xA"}],
            agent_addr="agent",
        )


def test_clear_assigns_uniform_price_and_rejects_unawarded_orders_with_real_solver():
    role = _make_role()
    orderbook = [
        {"bid_id": "s1", "blockchain_address": "0xs1", "volume": 5, "price": 12},
        {"bid_id": "s2", "blockchain_address": "0xs2", "volume": 4, "price": 15},
        {"bid_id": "d1", "blockchain_address": "0xd1", "volume": -3, "price": 20},
    ]
    product = (datetime(2026, 1, 1, 10, 0), datetime(2026, 1, 1, 11, 0), None)

    accepted_orders, rejected_orders, meta, flows = role.clear(orderbook, [product])

    assert {order["bid_id"] for order in accepted_orders} == {"s1", "d1"}
    assert {order["bid_id"] for order in rejected_orders} == {"s2"}
    assert all(order["accepted_price"] == 12 for order in accepted_orders)
    assert all(order["accepted_price"] == 0 for order in rejected_orders)
    assert meta[0]["supply_volume"] == 3
    assert meta[0]["demand_volume"] == 3
    assert flows == []


def test_clear_no_trade_with_real_solver_sets_zero_price():
    role = _make_role()
    orderbook = [
        {"bid_id": "s1", "blockchain_address": "0xs1", "volume": 5, "price": 12},
        {"bid_id": "d1", "blockchain_address": "0xd1", "volume": -5, "price": 10},
    ]
    product = (datetime(2026, 1, 1, 10, 0), datetime(2026, 1, 1, 11, 0), None)

    accepted_orders, rejected_orders, meta, flows = role.clear(orderbook, [product])

    assert accepted_orders == []
    assert {order["bid_id"] for order in rejected_orders} == {"s1", "d1"}
    assert all(order["accepted_volume"] == 0 for order in rejected_orders)
    assert all(order["accepted_price"] == 0 for order in rejected_orders)
    assert meta[0]["supply_volume"] == 0
    assert meta[0]["demand_volume"] == 0
    assert flows == []


def test_clear_multi_location_sets_prices_and_meta_per_location():
    role = _make_role(locations=("A", "B"))
    orderbook = [
        # market A
        {
            "bid_id": "A_s1",
            "blockchain_address": "0xA_s1",
            "volume": 5,
            "price": 10,
            "location": "A",
        },
        {
            "bid_id": "A_s2",
            "blockchain_address": "0xA_s2",
            "volume": 5,
            "price": 13,
            "location": "A",
        },
        {
            "bid_id": "A_d1",
            "blockchain_address": "0xA_d1",
            "volume": -4,
            "price": 20,
            "location": "A",
        },
        # market B
        {
            "bid_id": "B_s1",
            "blockchain_address": "0xB_s1",
            "volume": 4,
            "price": 8,
            "location": "B",
        },
        {
            "bid_id": "B_s2",
            "blockchain_address": "0xB_s2",
            "volume": 3,
            "price": 12,
            "location": "B",
        },
        {
            "bid_id": "B_d1",
            "blockchain_address": "0xB_d1",
            "volume": -3,
            "price": 18,
            "location": "B",
        },
    ]
    product = (datetime(2026, 1, 1, 10, 0), datetime(2026, 1, 1, 11, 0), None)

    accepted_orders, rejected_orders, meta, _ = role.clear(orderbook, [product])

    accepted_by_id = {o["bid_id"]: o for o in accepted_orders}
    rejected_ids = {o["bid_id"] for o in rejected_orders}
    meta_by_location = {m["location"]: m for m in meta}

    assert {"A_s1", "A_d1", "B_s1", "B_d1"} <= set(accepted_by_id)
    assert {"A_s2", "B_s2"} <= rejected_ids
    assert accepted_by_id["A_s1"]["accepted_price"] == 10
    assert accepted_by_id["A_d1"]["accepted_price"] == 10
    assert accepted_by_id["B_s1"]["accepted_price"] == 8
    assert accepted_by_id["B_d1"]["accepted_price"] == 8
    assert accepted_by_id["A_s1"]["accepted_volume"] > 0
    assert accepted_by_id["B_s1"]["accepted_volume"] > 0
    assert accepted_by_id["A_d1"]["accepted_volume"] < 0
    assert accepted_by_id["B_d1"]["accepted_volume"] < 0
    assert meta_by_location["A"]["supply_volume"] == 4
    assert meta_by_location["A"]["demand_volume"] == 4
    assert meta_by_location["B"]["supply_volume"] == 3
    assert meta_by_location["B"]["demand_volume"] == 3


def test_exclusive_bids_priority_A_d1_and_B_x():
    role = _make_role(locations=("A", "B"))
    orderbook = [
        # market A
        {
            "bid_id": "A_d1",
            "blockchain_address": "0xA_d1",
            "volume": -10,
            "price": 30,
            "location": "A",
        },
        {
            "bid_id": "A_local",
            "blockchain_address": "0xA_local",
            "volume": 10,
            "price": 10,
            "location": "A",
        },
        {
            "bid_id": "A_d2",
            "blockchain_address": "0xA_d2",
            "volume": -5,
            "price": 20,
            "location": "A",
        },  # this would be accepted if A_x would not be exclusive
        {
            "bid_id": "A_x",
            "blockchain_address": "0xA_x",
            "volume": 5,
            "price": 12,
            "location": "A",
            "exclusive_id": "X",
        },
        # market B
        {
            "bid_id": "B_d1",
            "blockchain_address": "0xB_d1",
            "volume": -5,
            "price": 40,
            "location": "B",
        },
        {
            "bid_id": "B_x",
            "blockchain_address": "0xB_x",
            "volume": 5,
            "price": 12,
            "location": "B",
            "exclusive_id": "X",
        },
    ]
    product = (datetime(2026, 1, 1, 10, 0), datetime(2026, 1, 1, 11, 0), None)

    accepted_orders, rejected_orders, meta, _ = role.clear(orderbook, [product])
    by_id = {o["bid_id"]: o for o in accepted_orders + rejected_orders}
    meta_by_location = {m["location"]: m for m in meta}

    assert by_id["A_d1"]["accepted_volume"] == -10
    assert by_id["A_local"]["accepted_volume"] == 10
    assert by_id["A_x"]["accepted_volume"] == 0
    assert by_id["B_x"]["accepted_volume"] == 5
    assert by_id["A_d2"]["accepted_volume"] == 0
    assert by_id["B_d1"]["accepted_volume"] < 0
    assert (by_id["A_x"]["accepted_volume"] / 5) + (
        by_id["B_x"]["accepted_volume"] / 5
    ) <= 1.0 + 1e-9
    assert meta_by_location["A"]["price"] == 10
    assert meta_by_location["B"]["price"] == 12


def test_exclusive_bid_link_accepted_A():
    role = _make_role(locations=("A", "B"))
    orderbook = [
        {
            "bid_id": "D1",
            "blockchain_address": "0xD1",
            "volume": -10,
            "price": 10,
            "location": "A",
            "exclusive_id": "X",
        },
        {
            "bid_id": "S1",
            "blockchain_address": "0xS1",
            "volume": 10,
            "price": 5,
            "location": "A",
        },
        {
            "bid_id": "D2",
            "blockchain_address": "0xD2",
            "volume": -10,
            "price": 8,
            "location": "B",
            "exclusive_id": "X",
        },
        {
            "bid_id": "S2",
            "blockchain_address": "0xS2",
            "volume": 10,
            "price": 4,
            "location": "B",
        },
    ]
    product = (datetime(2026, 1, 1, 10, 0), datetime(2026, 1, 1, 11, 0), None)
    accepted_orders, rejected_orders, meta, _ = role.clear(orderbook, [product])
    by_id = {o["bid_id"]: o for o in accepted_orders + rejected_orders}

    assert by_id["D1"]["accepted_volume"] == -10
    assert by_id["S1"]["accepted_volume"] == 10
    assert by_id["D2"]["accepted_volume"] == 0
    assert by_id["S2"]["accepted_volume"] == 0


def test_exclusive_bid_link_accepted_B():
    role = _make_role(locations=("A", "B"))
    orderbook = [
        {
            "bid_id": "D1",
            "blockchain_address": "0xD1",
            "volume": -10,
            "price": 10,
            "location": "A",
            "exclusive_id": "X",
        },
        {
            "bid_id": "S1",
            "blockchain_address": "0xS1",
            "volume": 10,
            "price": 7,
            "location": "A",
        },
        {
            "bid_id": "D2",
            "blockchain_address": "0xD2",
            "volume": -10,
            "price": 8,
            "location": "B",
            "exclusive_id": "X",
        },
        {
            "bid_id": "S2",
            "blockchain_address": "0xS2",
            "volume": 10,
            "price": 4,
            "location": "B",
        },
    ]
    product = (datetime(2026, 1, 1, 10, 0), datetime(2026, 1, 1, 11, 0), None)
    accepted_orders, rejected_orders, meta, _ = role.clear(orderbook, [product])
    by_id = {o["bid_id"]: o for o in accepted_orders + rejected_orders}

    assert by_id["D1"]["accepted_volume"] == 0
    assert by_id["S1"]["accepted_volume"] == 0
    assert by_id["D2"]["accepted_volume"] == -10
    assert by_id["S2"]["accepted_volume"] == 10


def test_exclusive_bid_same_market_A():
    role = _make_role(locations=("A"))
    orderbook = [
        {
            "bid_id": "D1",
            "blockchain_address": "0xD1",
            "volume": -10,
            "price": 10,
            "location": "A",
            "exclusive_id": "X",
        },
        {
            "bid_id": "D2",
            "blockchain_address": "0xD2",
            "volume": -10,
            "price": 12,
            "location": "A",
            "exclusive_id": "X",
        },
        {
            "bid_id": "S1",
            "blockchain_address": "0xS1",
            "volume": 10,
            "price": 5,
            "location": "A",
        },
        {
            "bid_id": "S2",
            "blockchain_address": "0xS2",
            "volume": 10,
            "price": 4,
            "location": "A",
        },
    ]
    product = (datetime(2026, 1, 1, 10, 0), datetime(2026, 1, 1, 11, 0), None)
    accepted_orders, rejected_orders, meta, _ = role.clear(orderbook, [product])
    by_id = {o["bid_id"]: o for o in accepted_orders + rejected_orders}

    assert by_id["D1"]["accepted_volume"] == 0
    assert by_id["D2"]["accepted_volume"] == -10
    assert by_id["S1"]["accepted_volume"] == 0
    assert by_id["S2"]["accepted_volume"] == 10


def test_clear_all_with_exclusive_missing():
    role = _make_role()
    orderbook = [
        {
            "bid_id": "D1",
            "blockchain_address": "0xD1",
            "volume": -10,
            "price": 10,
            "location": "A",
        },
        {
            "bid_id": "D2",
            "blockchain_address": "0xD2",
            "volume": -10,
            "price": 12,
            "location": "A",
        },
        {
            "bid_id": "S1",
            "blockchain_address": "0xS1",
            "volume": 10,
            "price": 5,
            "location": "A",
        },
        {
            "bid_id": "S2",
            "blockchain_address": "0xS2",
            "volume": 10,
            "price": 4,
            "location": "A",
        },
    ]
    product = (datetime(2026, 1, 1, 10, 0), datetime(2026, 1, 1, 11, 0), None)
    accepted_orders, rejected_orders, meta, _ = role.clear(orderbook, [product])
    by_id = {o["bid_id"]: o for o in accepted_orders + rejected_orders}

    assert by_id["D1"]["accepted_volume"] == -10
    assert by_id["D2"]["accepted_volume"] == -10
    assert by_id["S1"]["accepted_volume"] == 10
    assert by_id["S2"]["accepted_volume"] == 10


def _matches(order):
    return [
        (m["bid_id"], m["blockchain_address"], m["volume"])
        for m in json.loads(order["matches"])
    ]


def test_clear_matches_cheapest_supply_with_highest_demand():
    role = _make_role()
    orderbook = [
        {"bid_id": "s1", "volume": 5, "price": 10, "blockchain_address": "0xS1"},
        {"bid_id": "s2", "volume": 5, "price": 12, "blockchain_address": "0xS2"},
        {"bid_id": "s3", "volume": 5, "price": 30, "blockchain_address": "0xS3"},
        {"bid_id": "d1", "volume": -4, "price": 20, "blockchain_address": "0xD1"},
        {"bid_id": "d2", "volume": -3, "price": 25, "blockchain_address": "0xD2"},
    ]
    product = (datetime(2026, 1, 1, 10, 0), datetime(2026, 1, 1, 11, 0), None)

    accepted_orders, rejected_orders, _, _ = role.clear(orderbook, [product])
    by_id = {o["bid_id"]: o for o in accepted_orders + rejected_orders}

    # d2 pays most and gets the cheapest supply first
    assert _matches(by_id["s1"]) == [("d2", "0xD2", 3), ("d1", "0xD1", 2)]
    assert _matches(by_id["s2"]) == [("d1", "0xD1", 2)]
    assert _matches(by_id["d2"]) == [("s1", "0xS1", 3)]
    assert _matches(by_id["d1"]) == [("s1", "0xS1", 2), ("s2", "0xS2", 2)]
    assert _matches(by_id["s3"]) == []
    assert all(
        m["price"] == 12 for o in accepted_orders for m in json.loads(o["matches"])
    )


def test_clear_matched_volumes_add_up_to_accepted_volumes():
    role = _make_role()
    orderbook = [
        {"bid_id": "s1", "volume": 2.5, "price": 1, "blockchain_address": "0xS1"},
        {"bid_id": "s2", "volume": 1.5, "price": 2, "blockchain_address": "0xS2"},
        {"bid_id": "d1", "volume": -1, "price": 5, "blockchain_address": "0xD1"},
        {"bid_id": "d2", "volume": -2, "price": 4, "blockchain_address": "0xD2"},
        {"bid_id": "d3", "volume": -1, "price": 3, "blockchain_address": "0xD3"},
    ]
    product = (datetime(2026, 1, 1, 10, 0), datetime(2026, 1, 1, 11, 0), None)

    accepted_orders, _, _, _ = role.clear(orderbook, [product])

    for order in accepted_orders:
        matched = sum(m["volume"] for m in json.loads(order["matches"]))
        assert matched == pytest.approx(abs(order["accepted_volume"]))


def test_clear_matches_only_within_location():
    role = _make_role(locations=("A", "B"))
    orderbook = [
        {
            "bid_id": "A_s",
            "volume": 5,
            "price": 1,
            "location": "A",
            "blockchain_address": "0xAS",
        },
        {
            "bid_id": "A_d",
            "volume": -5,
            "price": 9,
            "location": "A",
            "blockchain_address": "0xAD",
        },
        {
            "bid_id": "B_s",
            "volume": 5,
            "price": 2,
            "location": "B",
            "blockchain_address": "0xBS",
        },
        {
            "bid_id": "B_d",
            "volume": -5,
            "price": 9,
            "location": "B",
            "blockchain_address": "0xBD",
        },
    ]
    product = (datetime(2026, 1, 1, 10, 0), datetime(2026, 1, 1, 11, 0), None)

    accepted_orders, _, _, _ = role.clear(orderbook, [product])
    by_id = {o["bid_id"]: o for o in accepted_orders}

    assert _matches(by_id["A_s"]) == [("A_d", "0xAD", 5)]
    assert _matches(by_id["B_d"]) == [("B_s", "0xBS", 5)]


def test_clear_no_trade_sets_empty_matches():
    role = _make_role()
    orderbook = [
        {"bid_id": "s1", "volume": 5, "price": 12, "blockchain_address": "0xS1"},
        {"bid_id": "d1", "volume": -5, "price": 10, "blockchain_address": "0xD1"},
    ]
    product = (datetime(2026, 1, 1, 10, 0), datetime(2026, 1, 1, 11, 0), None)

    _, rejected_orders, _, _ = role.clear(orderbook, [product])

    assert all(json.loads(o["matches"]) == [] for o in rejected_orders)


def _brp_orderbook():
    start, end = datetime(2026, 1, 1, 10, 0), datetime(2026, 1, 8, 10, 0)
    return [
        {
            "bid_id": "S_01_1",
            "unit_id": "S_01",
            "volume": 5,
            "price": 10,
            "c_rate": 1,
            "blockchain_address": "0xS1",
            "start_time": start,
            "end_time": end,
        },
        {
            "bid_id": "B_01_1",
            "unit_id": "B_01",
            "volume": -3,
            "price": 20,
            "c_rate": 1,
            "blockchain_address": "0xB1",
            "start_time": start,
            "end_time": end,
        },
        {
            "bid_id": "B_02_1",
            "unit_id": "B_02",
            "volume": -3,
            "price": 5,
            "c_rate": 1,
            "blockchain_address": "0xB2",
            "start_time": start,
            "end_time": end,
        },
    ]


def test_clear_does_not_send_market_results_without_brp_url(monkeypatch):
    monkeypatch.delenv("BRP_MARKET_RESULTS_URL", raising=False)
    monkeypatch.setattr(
        module.requests, "post", lambda *a, **k: pytest.fail("must not send")
    )
    product = (datetime(2026, 1, 1, 10, 0), datetime(2026, 1, 8, 10, 0), None)

    accepted_orders, _, _, _ = _make_role().clear(_brp_orderbook(), [product])

    assert len(accepted_orders) == 2


def test_clear_sends_trades_to_brp(monkeypatch):
    sent = []

    def fake_post(url, json, auth, timeout):
        sent.append({"url": url, "json": json, "auth": auth})
        return SimpleNamespace(status_code=200, raise_for_status=lambda: None)

    monkeypatch.setenv("BRP_MARKET_RESULTS_URL", "http://brp/market_results")
    monkeypatch.setenv("MARKET_RESULTS_PASSWORD", "pw")
    monkeypatch.setattr(module.requests, "post", fake_post)
    role = _make_role()
    role.marketconfig.market_id = "BatteryMarket"
    product = (datetime(2026, 1, 1, 10, 0), datetime(2026, 1, 8, 10, 0), None)

    accepted_orders, _, _, _ = role.clear(_brp_orderbook(), [product])

    assert len(sent) == 1
    assert sent[0]["url"] == "http://brp/market_results"
    assert sent[0]["auth"] == ("assume", "pw")
    payload = sent[0]["json"]
    assert payload["market_id"] == "BatteryMarket"
    assert payload["start_time"] == "2026-01-01T10:00:00"
    assert payload["end_time"] == "2026-01-08T10:00:00"
    # one entry per trade, not one per side
    assert len(payload["trades"]) == 1
    trade = payload["trades"][0]
    assert uuid.UUID(trade["trade_id"]).version == 4
    assert trade == {
        "trade_id": trade["trade_id"],
        "buyer_address": "0xB1",
        "seller_address": "0xS1",
        "volume_kwh": 3,
        "price": 10,
        "c_rate": 1,
    }
    # same trade_id as in the matches the agents get
    by_id = {o["bid_id"]: o for o in accepted_orders}
    for bid_id in ("S_01_1", "B_01_1"):
        assert [m["trade_id"] for m in json.loads(by_id[bid_id]["matches"])] == [
            trade["trade_id"]
        ]


def test_clear_sends_delivery_period_to_brp_without_trades(monkeypatch):
    sent = []

    def fake_post(url, json, auth, timeout):
        sent.append(json)
        return SimpleNamespace(status_code=200, raise_for_status=lambda: None)

    monkeypatch.setenv("BRP_MARKET_RESULTS_URL", "http://brp/market_results")
    monkeypatch.setattr(module.requests, "post", fake_post)
    role = _make_role()
    role.marketconfig.market_id = "BatteryMarket"
    product = (datetime(2026, 1, 1, 10, 0), datetime(2026, 1, 8, 10, 0), None)
    orderbook = [
        {"bid_id": "s1", "volume": 5, "price": 12, "blockchain_address": "0xS1"},
        {"bid_id": "d1", "volume": -5, "price": 10, "blockchain_address": "0xD1"},
    ]

    accepted_orders, _, _, _ = role.clear(orderbook, [product])

    assert accepted_orders == []
    assert sent == [
        {
            "market_id": "BatteryMarket",
            "start_time": "2026-01-01T10:00:00",
            "end_time": "2026-01-08T10:00:00",
            "trades": [],
        }
    ]


def test_clear_assigns_same_trade_id_to_both_sides():
    role = _make_role()
    orderbook = [
        {"bid_id": "s1", "volume": 5, "price": 10, "blockchain_address": "0xS1"},
        {"bid_id": "s2", "volume": 5, "price": 12, "blockchain_address": "0xS2"},
        {"bid_id": "d1", "volume": -4, "price": 20, "blockchain_address": "0xD1"},
        {"bid_id": "d2", "volume": -3, "price": 25, "blockchain_address": "0xD2"},
    ]
    product = (datetime(2026, 1, 1, 10, 0), datetime(2026, 1, 1, 11, 0), None)

    accepted_orders, _, _, _ = role.clear(orderbook, [product])
    by_id = {o["bid_id"]: o for o in accepted_orders}

    def trade_ids(order, counterpart):
        return [
            m["trade_id"]
            for m in json.loads(order["matches"])
            if m["bid_id"] == counterpart
        ]

    for seller, buyer in (("s1", "d2"), ("s1", "d1"), ("s2", "d1")):
        assert trade_ids(by_id[seller], buyer) == trade_ids(by_id[buyer], seller)
        assert len(trade_ids(by_id[seller], buyer)) == 1

    all_ids = [m["trade_id"] for m in json.loads(by_id["s1"]["matches"])] + [
        m["trade_id"] for m in json.loads(by_id["s2"]["matches"])
    ]
    assert len(set(all_ids)) == 3
    assert all(uuid.UUID(i).version == 4 for i in all_ids)
