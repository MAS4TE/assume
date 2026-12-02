<!--
SPDX-FileCopyrightText: ASSUME Developers
SPDX-FileCopyrightText: MAS4TE Developers

SPDX-License-Identifier: AGPL-3.0-or-later
-->

# MAS4TE Market Simulation, based on ASSUME

This repository is the market simulation of the **MAS4TE** project. It is a fork of
**ASSUME**, the open-source toolbox for agent-based electricity market simulations, and
adds the markets of MAS4TE on top of it. The project work lives on the branch `mas4te`
(the default branch of this fork).

> **Looking for ASSUME itself?** This is not the official ASSUME repository. For the
> framework, its documentation and releases, go to
> [assume-framework/assume](https://github.com/assume-framework/assume) and
> [assume.readthedocs.io](https://assume.readthedocs.io/).

## The MAS4TE project

MAS4TE (*Multi-Agent Systems for Trading Energy*) develops a platform on which
households share battery storage peer-to-peer, across the borders of the Euregio
Meuse-Rhine (Limburg, Wallonia, North Rhine-Westphalia). Households without a battery rent
storage capacity, households with a battery rent out the capacity they do not need. Every
household is represented by its own AI agent: it decides on the bids, using an optimiser
that values storage for the household, and explains to its user in a chat what it did.
Trades are identified by blockchain addresses, and the battery schedules that follow from
them are exchanged via a balance responsible party (BRP). Pilots are planned in Heerlen,
Liège and Eupen, with a focus on neighbourhoods where affordable energy is a challenge.

**Partners:** [Open Universiteit](https://www.ou.nl/) (Open University of the
Netherlands, coordinator), [Boosting Alpha](https://www.boostingalpha.com/),
[Climate Cities](https://climate-cities.com/) (Eupen), [Université de Liège](https://www.uliege.be/),
[FH Aachen University of Applied Sciences](https://www.fh-aachen.de/) and
[Forschungszentrum Jülich](https://www.fz-juelich.de/).

**Funding:** MAS4TE is co-funded by the European Union through the
[Interreg Euregio Meuse-Rhine](https://www.interregemr.eu/) programme. The work of
FH Aachen is additionally funded by the state of North Rhine-Westphalia.

## What this repository does

This repository provides the **markets**, nothing else. It runs the auctions, clears them
and reports the results. It does not bid: all bids come from the AI agents of the
households, which run outside of ASSUME and bring their own data (load, PV, prices,
electric vehicles). ASSUME therefore needs no input data about the households.

Two markets are simulated:

- **Battery market** (`BatteryMarket`): storage rent. Once a week the agents bid for (or
  offer) storage capacity for the following week, at a price per kWh for the whole week.
  The clearing optimises the welfare per location and matches buyers with sellers; every
  match becomes a trade with its own `trade_id`.
- **Community energy-only market** (`CommunityEOM`, off by default): energy in 15-minute
  blocks, cleared pay-as-clear every hour.

## How it works

```mermaid
sequenceDiagram
    participant A as ASSUME<br/>(this repository)
    participant AG as AI agents<br/>(communications_agent)
    participant BRP as BRP<br/>(brp-party)

    A->>AG: market_open via MQTT (market, open products)
    AG->>A: bids via MQTT (price, quantity, blockchain address)
    A->>A: clearing (BatteryClearing)
    A->>AG: market result incl. matches and trade_ids
    A->>BRP: HTTP POST /market_results (trades)
    AG->>BRP: buyers send their battery schedule (trade_ids)
    BRP->>AG: sellers fetch their share and report what they ran
```

Each household is a unit of the simulation (`MAS4TEUnit`, buyers `B_xx`, sellers `S_xx`).
Its bidding strategy does not compute bids itself: it publishes the open market to the
unit's AI agent via MQTT and waits for the agent's bids. After the clearing, every agent
gets its result, and the trades of the battery market are sent to the BRP, which handles
the schedules from then on. The simulation results (orders, market results, cashflows of
the units) are stored in the usual ASSUME database.

## Related repositories

| Repository | Role |
| ---------- | ---- |
| [MAS4TE/assume](https://github.com/MAS4TE/assume) | This repository: markets and clearing |
| [MAS4TE/communications_agent](https://github.com/MAS4TE/communications_agent) | The AI agents of the households: bidding, schedules, chat |
| [MAS4TE/brp-party](https://github.com/MAS4TE/brp-party) | The BRP: stores the trades, distributes and validates the battery schedules |
| [MAS4TE/battery-utility-calculator](https://github.com/MAS4TE/battery-utility-calculator) | Battery Utility Calculator (BUC): optimiser that values storage for a household |
| [MAS4TE/organisation](https://github.com/MAS4TE/organisation) | Concepts, diagrams and product definitions of the project |

## What it builds on

[ASSUME](https://github.com/assume-framework/assume) is an agent-based simulation
toolbox for electricity markets: it provides the simulation world, market operators with
configurable products and clearing mechanisms, unit operators that collect the bids of
their units, and the output of all results to a database. MAS4TE uses all of this as is
and adds its own parts in the folder [`mas4te/`](./mas4te/):

- a unit type (`MAS4TEUnit`) for households and storage providers,
- bidding strategies that hand the bidding over to the AI agents via MQTT,
- the clearing of the battery market (`BatteryClearing`), including the report to the BRP,
- the scenario (`simulation.py`) that puts it together.

These parts are registered with the ASSUME `World` by `simulation.py`; the ASSUME package
itself is only changed minimally (robustness fixes in `assume/common`). The fork is based
on ASSUME as of October 2025. Storage is modelled with the
[Battery Utility Calculator](https://github.com/MAS4TE/battery-utility-calculator).

## Getting started

```bash
git clone https://github.com/MAS4TE/assume.git
cd assume
pip install -e .        # also installs the BUC from git, so git is needed
cp mas4te/.example.env mas4te/.env   # then fill in MQTT broker and BRP
python mas4te/simulation.py
```

The simulation needs an MQTT broker that it and the AI agents reach, and it waits for the
bids of the agents, so the agents of the `communications_agent` have to run with matching
unit IDs.

Everything else (layout of `mas4te/`, configuration, MQTT topics and bid formats, the
report to the BRP, tests) is described in **[mas4te/README.md](./mas4te/README.md)**.

## Other ASSUME features

All features of ASSUME are still part of this fork (other markets and units, scenario
loaders, reinforcement learning, the Docker setup with TimescaleDB and Grafana, the
examples in `examples/`). They are not used by MAS4TE and not maintained here; see the
[ASSUME documentation](https://assume.readthedocs.io/) for them. To use ASSUME for other
purposes, install it from the [official repository](https://github.com/assume-framework/assume)
or from PyPI (`pip install assume-framework`) instead of this fork.

## Credits

This work would not be possible without ASSUME. ASSUME is developed by a collaborative
team of researchers from INATECH at the University of Freiburg, IISM at Karlsruhe Institute
of Technology, Fraunhofer Institute for Systems and Innovation Research, Fraunhofer
Institution for Energy Infrastructures and Geothermal Energy, and FH Aachen University of
Applied Sciences, funded by the German Federal Ministry for Economic Affairs and Climate
Action (BMWK). See the [list of ASSUME developers](https://assume.readthedocs.io/en/latest/developers.html).

If you use this work, please cite ASSUME:

* Nick Harder, Kim K. Miskiw, Manish Khanra, Florian Maurer, Parag Patil, Ramiz Qussous,
  Christof Weinhardt, Marian Klobasa, Mario Ragwitz, Anke Weidlich,
  [ASSUME: An agent-based simulation framework for exploring electricity market dynamics with reinforcement learning](https://www.sciencedirect.com/science/article/pii/S2352711025001438),
  *SoftwareX*, Volume 30, 2025, Article 102176.

```bibtex
@article{ASSUME,
  title = {{ASSUME: An agent-based simulation framework for exploring electricity market dynamics with reinforcement learning}},
  author = {Harder, Nick and Miskiw, Kim K and Khanra, Manish and Maurer, Florian and Patil, Parag and Qussous, Ramiz and Weinhardt, Christof and Klobasa, Marian and Ragwitz, Mario and Weidlich, Anke},
  journal = {SoftwareX},
  volume = {30},
  pages = {102176},
  year = {2025},
  issn = {2352-7110},
  doi = {10.1016/j.softx.2025.102176},
  url = {https://www.sciencedirect.com/science/article/pii/S2352711025001438}
}
```

## License

ASSUME: Copyright 2022-2025 [ASSUME developers](https://assume.readthedocs.io/en/latest/developers.html).
MAS4TE additions (`mas4te/`, `tests/test_mas4te_*.py`): Copyright MAS4TE developers.

Licensed under the [GNU Affero General Public License v3.0](./LICENSES/AGPL-3.0-or-later.txt),
like ASSUME. This strong copyleft license requires that any derivative work is licensed
under the same terms.
