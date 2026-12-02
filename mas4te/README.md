<!--
SPDX-FileCopyrightText: MAS4TE Developers

SPDX-License-Identifier: AGPL-3.0-or-later
-->

# MAS4TE simulation

ASSUME simulation of the MAS4TE battery market: households rent storage from storage
providers once a week, optionally next to a community energy-only market. The bids do
not come from ASSUME itself but from external AI agents (`communications_agent`), which
ASSUME talks to via MQTT. After each clearing of the battery market, the trades are
reported to the BRP (`brp-party`).

What the MAS4TE project is, how this repository fits in and what it builds on is
described in the [README of the repository](../README.md). This file covers the details
of the simulation.

## Layout

```
mas4te/
  simulation.py        # entry point: markets, units, data, run
  strategies/          # bidding strategies: bids come from the AI agents via MQTT
    mqtt_agent_strategy.py      #   base class: market_open -> bids -> market result
    battery_market_strategy.py  #   BatteryMarket (storage rent)
    community_eom_strategy.py   #   CommunityEOM (energy in 15-minute blocks)
  clearing/            # market clearing
    battery_market_clearing.py  #   BatteryClearing: optimisation, matching, BRP report
  units/               # unit types
    mas4te_unit.py              #   MAS4TEUnit: household / storage provider with BUC storage
  .example.env         # template for .env
```

Unit type, strategies and clearing are not part of the ASSUME package; `simulation.py`
registers them with the `World` (`unit_type="mas4te"`, `battery_market_strategy`,
`community_eom_strategy`, `battery_clearing`). Tests: `tests/test_mas4te_*.py` in the
repository root.

## Setup

From the repository root:

```bash
pip install -e .
```

This also installs the battery utility calculator (BUC). It is not on PyPI, so
`pyproject.toml` takes it from the default branch (`main`) of
<https://github.com/MAS4TE/battery-utility-calculator>, which needs `git` on the machine.
`pip install -e .` does not update it later on; to get the current `main`:

```bash
pip install --force-reinstall --no-deps "battery-utility-calculator @ git+https://github.com/MAS4TE/battery-utility-calculator"
```

To work on the BUC itself, install a local checkout over it:
`pip install -e ../battery-utility-calculator`.

Then:

1. Copy `.example.env` to `.env` (next to `simulation.py`) and fill it in, see
   [Configuration](#configuration).
2. Start an MQTT broker (e.g. Mosquitto) that ASSUME and the AI agents both reach.

## Run

```bash
python mas4te/simulation.py
```

All paths are relative to `simulation.py`, so it can be started from any directory.
The simulation waits for the bids of every unit's AI agent, so the agents of the
`communications_agent` have to run as well, with matching unit IDs (`B_01`, `S_01`, …).

What is simulated (period, number of buyers and sellers, storage parameters, whether the
community market is on) is set in `simulation.py` itself (`init`, `ENABLE_COMMUNITY_EOM`).
The simulation runs in 15-minute steps, the length of the community market's products;
the results of a unit (`unit_dispatch`) have one row per step.

## Configuration

`simulation.py` loads `mas4te/.env` on start; variables already set in the environment
take precedence. Empty values fall back to the default.

| Variable | Default | Purpose |
| -------- | ------- | ------- |
| `MQTT_HOST` | `localhost` | MQTT broker of the AI agents |
| `MQTT_PORT` | `1883` | Port of the broker |
| `MQTT_USERNAME` / `MQTT_PASSWORD` | – | Login, only if the broker requires one |
| `MQTT_TLS` | `false` | `true` connects via TLS (usually with port `8883`) |
| `BRP_MARKET_RESULTS_URL` | – | `POST /market_results` of the BRP; empty = nothing is sent |
| `MARKET_RESULTS_PASSWORD` | – | Password of the user `assume` at the BRP (not the agents' password) |
| `MAS4TE_DB_URI` | `sqlite:///<mas4te>/new-mas4te-assume.db` | Database for the results, e.g. `postgresql://assume:assume@localhost:5432/assume` |

## Input data

ASSUME needs no input data: the bids come from the AI agents, which bring their own
data (load, PV, prices, EV). ASSUME only provides the markets.

## Interfaces

### MQTT (AI agents)

Per unit and market there are three topics. `<prefix>` is `mas4te` for the battery
market and `mas4te/community_eom` for the community market, `<id>` the unit ID:

| Topic | Direction | Content |
| ----- | --------- | ------- |
| `<prefix>/market/status_agent<id>` | ASSUME → agent | `market_open`: market config and open products |
| `<prefix>/bids/agent<id>` | agent → ASSUME | Bids (one object or a list) |
| `<prefix>/results/agent<id>` | ASSUME → agent | Receipt of the bids, after the clearing the market result incl. `matches` |

Bids on the battery market: `bid_id`, `price`, `quantity` (positive, the sign comes from
the role of the unit), `blockchain_address`, optionally `location` and `exclusive_id`.
The `price` is the rent per kWh for the whole product (one week), paid once; the units'
`storage_cashflow` spreads it evenly over the product's time steps.
Bids on the community market additionally name their period with `start_time` and the
direction with `side` (`buy`/`sell`) or a signed `volume`; the price is per kWh, the
volume in kW, so a 15-minute block costs `price * volume / 4` (`energy_cashflow`). Details
are in the docstrings of the strategies.

### BRP

After each clearing of the battery market, `BatteryClearing` sends the trades to
`BRP_MARKET_RESULTS_URL` (HTTP Basic Auth, user `assume`): market, delivery period and per
trade `trade_id`, `buyer_address`, `seller_address`, `volume_kwh`, `price`, `c_rate`. The
period is sent also if nothing was traded, so the BRP can replace an earlier result. A BRP
that is unreachable is logged and does not stop the simulation. The agents get the same
`trade_id`s in the `matches` of their market result.

## Tests

From the repository root:

```bash
pytest tests/test_mas4te_unit.py tests/test_mas4te_battery_clearing.py tests/test_mas4te_market_strategies.py
```

They need neither a broker nor the BRP.
