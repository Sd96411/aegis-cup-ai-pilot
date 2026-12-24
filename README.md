# Aegis Cup 2026: Rule-Based Pilot for a 1v1 Flight-Simulation Contest

A rule-based autonomous pilot for a JSBSim F-16 six-degree-of-freedom simulator, written in pure NumPy with no learned
weights. It runs at **0.35 ms per 60 Hz frame on average** (p99 0.46 ms, max 0.96 ms over a full 5,715-frame match on a
laptop i7-9750H) and connects to the organizer's real-time UDP host.

Built for the **2026 Aegis Cup Defense AI Challenge, AI Pilot Arena** (2026-11-07/08, NCKU, 49 teams).
**Result: eliminated in the first round; official Certificate of Completion.**

![Official match broadcast, round 1 (my pilot in red; team names cropped)](media/match_clip.gif)

*Official match broadcast, round 1. My pilot is red; the team-name banner is cropped out.*

## What this repo is about

The scoring rules make every match a precision contest: a few frames of nose-on tracking outweigh a whole match of
positional points. So the main work was not inventing tactics but **building an evaluation process that could tell a
real improvement from noise**, and then finding what actually limited performance.

## Results (local simulation, official opening geometry)

Final deployed version **V22**, compared with the previous version V18, against the strongest sparring pilot
(Apex V17) on three seed blocks never used during development:

| Fresh seed block (80 games, both seats) | V22 | V18 |
|---|---:|---:|
| 510000 | 42 | 37 |
| 530000 | 61 | 42 |
| 540000 | 51 | 28 |
| **Total** | **154 / 240 (64.2%)** | 107 / 240 (44.6%) |

- Against the second sparring pilot (Ace): 75/80. Against the organizer's reinforcement-learning baseline: 80/80.
- 0 crashes; time over the 9 G limit at most 0.02 s (limit 0.1 s).
- Official-opening win rate against Apex, version by version: 0% (V8) → 10% (V14) → 19% (V16) → 36% (V18) → 64% (V22).

These are simulation results against sparring pilots, not results against other contest teams.
Sources: [`results/`](results/).

## Evaluation process

- **Per-game result cache** keyed by `pilot hash | opponent hash | scenario | seat | seed`. When an opponent changes,
  its keys become invalid automatically; identical games are never re-run.
- **Paired seeds.** Candidate and incumbent play exactly the same games, so gains are counted game by game.
- **Three-stage pruning sweep** (10 → 40 → 80 games).
- **Separate development and acceptance blocks.** Every promotion decision uses a seed block never played before;
  a block is retired once used.
- **Promotion gates**, all required: not worse than the incumbent on the official opening; at most 10 games worse on a
  200-game random-opening block; 0 crashes; full regression suite 56/56; over-limit G time < 0.1 s.
- **Noise budget.** One 80-game block has a standard deviation of about 4.4 games, so a change is judged on at least
  160 paired games and a gap of at least 10 games.

Details: [`docs/EVALUATION.md`](docs/EVALUATION.md).

## The key finding

The decisive gain (V18 → V22: +36/160 on development blocks, +47/240 on acceptance blocks) came from removing a
constraint the project had added itself.

1. V16 added a safety rule to fix a low-altitude crash: below 2,500 ft, a large re-orientation may not use a
   downward turn plane.
2. Two-sided telemetry later showed that in the official opening, the turning fight mostly happens at 1,200–2,400 ft.
   The rule therefore forced every large turn to go level or up, and the pilot lost about 45 kt in 10 s while the
   opponent stayed low and fast.
3. Lowering the threshold to 1,500 ft fixed it with no new crashes. Removing the rule entirely was worse (73/160),
   so the rule was useful; its threshold sat inside the operating range.

Before this, about ten sweep batches were spent on a diagnosis that turned out to be a **measurement artifact**: the
opponent's G had been estimated by differencing its velocity, while our own G came from the true sensor reading.
Read the same way, both sides were symmetric (5.04 vs 5.08 G).

Full write-up: [`docs/POSTMORTEM.md`](docs/POSTMORTEM.md).

## Architecture

```
obs (26 doubles, 60 Hz UDP)
  └─ perceive: relative geometry, line-of-sight rate, closure; opponent attitude estimated from its acceleration
      └─ decide: priority-ordered modes
           ground-proximity recovery > extend > opening > head-on pass (fine PI tracking)
           > defend > lag / high yo-yo > close tracking > lead pursuit
      └─ filters: collision avoidance, altitude floor, speed cap
      └─ fly: pointing error → angular-rate command → required lift vector → (bank angle, normal G)
           roll loop → aileron;  G loop (PI, scheduled on dynamic pressure) + pitch damping → elevator
```

On the first frame the pilot classifies the opening geometry and loads either the `OFFICIAL` or the `LEGACY`
parameter set, so tuning for the official opening cannot regress other scenarios.
Details: [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md).

## Repository layout

```
pilot/      challenger_v22.py (final), challenger_v18.py (baseline), entry point, regression tests
sparring/   Apex (v10–v17) and Ace: separately developed sparring pilots, used only as black boxes during development
arena/      arena.py: a local re-implementation of the published rules and scoring
tools/      ev2 (worker pool), evalx (cached paired evaluation), sw8 (pruning sweep), telem (telemetry), timing
results/    gate and confirmation summaries for V22 and V18, per-frame timing
docs/       ARCHITECTURE, EVALUATION, POSTMORTEM, EVOLUTION (version table), ENV_FACTS (simulator measurements)
media/      match clip
```

Only the final version and its baseline are included; the version history is in
[`docs/EVOLUTION.md`](docs/EVOLUTION.md). Most internal documents and code comments are in Traditional Chinese.

## Running it

The organizer's environment is **not included**: the simulator wrapper (`envs/`), the aircraft model (`aircraft/`), the
host program, the baseline model weights and the competition documents. To run anything:

1. Obtain the official contest kit (`AirCombat_Train_Test`).
2. Copy `pilot/*.py`, `sparring/*.py` and `arena/arena.py` into the kit directory.
3. Set `AIRCOMBAT_ROOT=<kit dir>` and run, for example:

```
python -X utf8 tools/evalx.py <kit>/challenger_v22.py --official --off 510000 --n 40 --seed0 510000 --base <kit>/challenger_v18.py
python -X utf8 tools/telem.py challenger_v22.py 350000,360000 40 apex
python -X utf8 tools/timing_v22.py
```

Python 3.12, NumPy, JSBSim (`pip install jsbsim`). The baseline opponent also needs stable-baselines3 and the
official weights.
