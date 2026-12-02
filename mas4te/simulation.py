# SPDX-FileCopyrightText: MAS4TE Developers
#
# SPDX-License-Identifier: AGPL-3.0-or-later

import logging
import os
from datetime import datetime, timedelta
from pathlib import Path

from battery_utility_calculator import Storage
from clearing import BatteryClearing
from dateutil import rrule as rr
from dotenv import load_dotenv
from strategies import BatteryMarketStrategy, CommunityEOMStrategy
from units import STORAGE_PRODUCT, MAS4TEUnit

from assume import World
from assume.common.fast_pandas import FastIndex
from assume.common.forecasts import NaiveForecast
from assume.common.market_objects import MarketConfig, MarketProduct
from assume.markets.clearing_algorithms import PayAsClearRole

log = logging.getLogger(__name__)

MAS4TE_DIR = Path(__file__).resolve().parent
# settings of the simulation, see .example.env
load_dotenv(MAS4TE_DIR / ".env")

# community energy-only market (CommunityEOM) next to the battery market,
# off by default; True adds the market and lets every household bid on it
ENABLE_COMMUNITY_EOM = False


def init(world: World, n=1):
    print("init world")
    # set start and end date
    # start = datetime(2023, 1, 1, hour=13)
    # end = datetime(2023, 1, 29, hour=13)
    original_start = datetime(2023, 5, 1, hour=13)
    # original_end   = datetime(2023, 6, 4, hour=13)
    # original_end = datetime(2023, 11, 26, hour=13)  # 47 weeks after original_start
    # original_end = datetime(2023, 1, 8, hour=13)

    SHIFT_WEEKS = 1  # 4 weeks = same weekday
    shift = timedelta(weeks=SHIFT_WEEKS)

    start = original_start + shift
    # end   = original_end + shift
    # end = datetime(2024, 1, 5, hour=13)
    end = datetime(2023, 7, 5, hour=13)

    # create index
    # 15 minutes: the products of the community market are 15-minute blocks, an
    # hourly index would drop their results (they lie between the index steps)
    index = FastIndex(start, end, freq="15min")

    # set simulation ID
    simulation_id = "mas4te_simulation_test"

    # register the MAS4TE unit and bidding strategies
    world.unit_types["mas4te"] = MAS4TEUnit
    world.bidding_strategies["battery_market_strategy"] = BatteryMarketStrategy
    world.bidding_strategies["community_eom_strategy"] = CommunityEOMStrategy

    # add possible clearing mechanism
    world.clearing_mechanisms["battery_clearing"] = BatteryClearing
    world.clearing_mechanisms["pay_as_clear"] = PayAsClearRole

    # set up world
    world.setup(
        start=start,
        end=end,
        save_frequency_hours=48,
        simulation_id=simulation_id,
    )

    # create market design
    battery_market = MarketConfig(
        market_id="BatteryMarket",
        opening_hours=rr.rrule(
            rr.WEEKLY,
            interval=1,
            dtstart=start,
            until=end,
            cache=True,  # weekly battery market with the next week tradeable
        ),
        opening_duration=timedelta(hours=1),
        market_mechanism="battery_clearing",
        # storage rent, not energy: kept out of the units' power (outputs["energy"]),
        # its price is paid once for the whole product (MAS4TEUnit.calculate_cashflow)
        product_type=STORAGE_PRODUCT,
        market_products=[
            MarketProduct(
                duration=timedelta(
                    hours=24 * 7
                ),  # each product (storage rent) will be 1 week
                count=1,  # we will only trade the next week, not any week after that
                first_delivery=timedelta(hours=12),
            )
        ],  # delivery will take place 12 hours after market close
        additional_fields=["c_rate", "blockchain_address"],
        param_dict={"allowed_c_rates": [1]},
        minimum_bid_price=0,
        volume_unit="kW",
    )

    # community energy-only market: energy in 15-minute blocks, pay-as-clear
    community_eom = MarketConfig(
        market_id="CommunityEOM",
        opening_hours=rr.rrule(
            rr.HOURLY, interval=1, dtstart=start, until=end, cache=True
        ),
        opening_duration=timedelta(hours=1),
        market_mechanism="pay_as_clear",
        # ASSUME writes the "energy" market result to the units' power column
        product_type="energy",
        market_products=[
            MarketProduct(
                duration=timedelta(
                    minutes=15,
                ),
                count=4 * 24,  # next day in 15-minute-blocks
                first_delivery=timedelta(minutes=15),
            )
        ],
        additional_fields=["blockchain_address"],
        maximum_bid_price=3,
        minimum_bid_price=-0.5,
        volume_unit="kW",
        price_unit="€/kWh",
    )

    # market and the strategy the units bid on it with
    markets = {battery_market.market_id: (battery_market, "battery_market_strategy")}
    if ENABLE_COMMUNITY_EOM:
        markets[community_eom.market_id] = (community_eom, "community_eom_strategy")

    marketdesign = [market for market, _ in markets.values()]
    bidding_strategies = {
        market_id: strategy for market_id, (_, strategy) in markets.items()
    }

    # create and add market operator
    mo_id = "market_operator"
    world.add_market_operator(id=mo_id)

    # add market to world
    for market_config in marketdesign:
        world.add_market(mo_id, market_config)

    ##################################################
    # SET THE NUMBER OF DEMAND AND SUPPLY UNITS HERE #
    ##################################################
    n_demand_units = 2
    n_supply_units = 2

    # actually create and add the demand units
    for i in range(n_demand_units):
        print("demand unit ", i)
        id_buy = "0" + str(i + 1) if i < 9 else str(i + 1)
        world.add_unit_operator(id=f"storage_demand_operator_{id_buy}")
        world.add_unit(
            id=f"B_{id_buy}",
            # id = id_buy,
            unit_type="mas4te",
            unit_operator_id=f"storage_demand_operator_{id_buy}",
            unit_params={
                "baseline_storage": Storage(
                    id=0, c_rate=1, volume=0, charge_efficiency=1
                ),  # unit has no storage
                "bidding_strategies": bidding_strategies,
                "bidding_params": {
                    "role": "buy",
                    # "unit_id" : id_buy,
                    # fallback only, every auction passes its own market config
                    "market_config": battery_market,
                },
                "technology": "demand",
            },
            # the bids come from the AI agents with their own data, the forecaster
            # only gives the unit its time index
            forecaster=NaiveForecast(index=index),
        )

    # actually create and add the supply units
    for i in range(n_supply_units):
        print("supply unit ", i)
        id_sell = "0" + str(i + 1) if i < 9 else str(i + 1)
        # id_sell = id_sell = str(i).zfill(3)
        world.add_unit_operator(f"storage_provider_operator_{id_sell}")
        world.add_unit(
            # id=f"storage_provider_{id_sell}",
            id=f"S_{id_sell}",
            unit_type="mas4te",
            unit_operator_id=f"storage_provider_operator_{id_sell}",
            unit_params={
                "baseline_storage": Storage(
                    id=0, c_rate=1, volume=5, charge_efficiency=0.95
                ),
                "bidding_strategies": bidding_strategies,
                "bidding_params": {
                    "role": "sell",
                    # "unit_id" : id_sell,
                    # fallback only, every auction passes its own market config
                    "market_config": battery_market,
                },
                "technology": "battery_storage",
            },
            forecaster=NaiveForecast(index=index),
        )


if __name__ == "__main__":
    # e.g. postgresql://assume:assume@localhost:5432/assume, see .example.env
    db_uri = os.getenv(
        "MAS4TE_DB_URI", f"sqlite:///{MAS4TE_DIR / 'new-mas4te-assume.db'}"
    )
    world = World(database_uri=db_uri, log_level="ERROR")
    init(world)
    logging.getLogger("gurobipy").setLevel(logging.WARNING)  # suppress gurobipy logs
    world.run()
