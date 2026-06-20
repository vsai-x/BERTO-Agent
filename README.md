# BERTO Power-Savings Agent

An agent that allocates [BERTO](https://arxiv.org/abs/2512.05721)'s natural-language operator preferences across a network of cellular cell-pairs to hit a power-savings target under a per-cell service-quality constraint.

BERTO (accepted, IEEE Wireless Communications Letters) is a BERT-based model that lets a network operator steer power-saving predictions using one of five trained natural-language prompts — e.g. *"Focus on power savings"* — instead of retraining or manually tuning parameters. This project wraps BERTO as a **tool** and builds an agent on top of it that solves a problem BERTO alone doesn't: given a network-wide power-savings target, *which prompt should be applied to which cell-pair* to reach it, while respecting per-cell service constraints?

## The problem

BERTO's paper reports results aggregated across 428 cells (214 co-located cell-pairs). In a real deployment, an operator doesn't want to manually pick a prompt for every pair — they want to state an intent ("save 400W tonight, but don't let any sector's quality drop too far") and have the system figure out the allocation. That allocation is a real decision problem: each cell-pair has its own efficiency profile, and BERTO only exposes five discrete operating points per pair, not a continuous dial.

## What's in this repo

- **`berto_mock.py`** — a stand-in for the real BERTO model, reproducing its key structural property: five fixed operator-prompt categories, each mapped to a different `q` value in BERTO's Balancing Loss Function, each yielding a different (non-continuous) power-savings / throughput-loss tradeoff per cell-pair. Swap `call_berto()` for a real inference call to a trained BERTO checkpoint — the input/output shape is designed so the agent logic needs no changes.
- **`agent.py`** — the agent: round-robin allocation across cell-pairs under a **hard** per-pair throughput-loss constraint, with lazy, cached querying of BERTO.

### Design evolution (`strategies/`)

This project went through two earlier designs before arriving at the current one — kept here because the reasoning behind each rejection is part of the engineering story:

1. **Continuous binary search** *(not preserved in this repo)* — an early version assumed BERTO accepted a continuous "preference" dial and binary-searched it to hit a target. Re-reading the paper showed this was wrong: BERTO was fine-tuned on exactly five discrete prompt categories, not a continuous input space.
2. **`strategies/v2_greedy_soft_constraint/`** — corrected to use the real five-prompt structure, allocating across multiple cell-pairs greedily (always taking the step with the best savings-per-unit-of-throughput-loss), treating the per-pair constraint as *soft* — violations allowed but flagged.
3. **`strategies/v3_round_robin_hard_constraint/`** (current / `agent.py`) — for deployments where the throughput-loss constraint is a hard SLA rather than a soft preference, this version escalates cell-pairs in round-robin order and **permanently locks** any pair where the next escalation would breach the constraint, rather than ever crossing it.

## How the agent works

1. **Feasibility check** — any cell-pair whose most conservative setting *already* exceeds the hard threshold is excluded immediately (a real edge case: some cells simply can't meet a tight constraint at any operating point).
2. **Round-robin escalation** — cycle through remaining cell-pairs. On each pair's turn, peek at its next prompt level; if that would breach the threshold, lock the pair permanently; otherwise advance it one level.
3. **Lazy, cached BERTO calls** — each `(cell-pair, prompt-level)` combination is queried at most once and cached. For an 8-pair demo this cuts calls from 40 (naive: every pair × every prompt, upfront) to ~13 in the typical case.
4. **Stop conditions** — converges when the network-wide target is met; reports `converged: False` honestly if every pair locks before the target is reached, along with exactly which pairs blocked further progress.

```python
from agent import run_hard_constraint_agent

outcome = run_hard_constraint_agent(
    cell_pair_ids=["pair_00", "pair_01", ...],
    efficiency_factors={"pair_00": 1.8, ...},
    target_savings_w=400.0,
    hard_loss_threshold_pct=0.03,
)
# {"converged": True, "achieved_savings_w": 427.91, "berto_calls_made": 13, ...}
```

## Where the LLM fits

The allocation loop itself is intentionally **not** LLM-driven — it's a deterministic, auditable algorithm, which matters for a network-operations decision that needs to be reproducible and explainable. An LLM sits at the boundary instead:

- **Parsing operator intent** — turning a free-text instruction into `target_savings_w` and `hard_loss_threshold_pct`, asking a clarifying question if the instruction is ambiguous.
- **Explaining the result** — turning the structured output (assignment, converged flag, locked pairs) into a natural-language answer for the operator.

This mirrors a design principle from Anthropic's ["Building Effective Agents"](https://www.anthropic.com/research/building-effective-agents): start with the simplest reliable pattern, and only hand control to a model where genuine open-ended reasoning is required — not for steps that have a clean, verifiable, rule-based answer.

## Status

Built around a mock BERTO implementation for development and testing. The real BERTO checkpoint is not included in this repo. To use a trained model, replace `call_berto()` in `berto_mock.py` with a real forward pass — see the docstring in that file for the exact swap-in point.

## Reference

Shankar, N. P., Singh, V., Kalyani, S., & Maciocco, C. *BERTO: an Adaptive BERT-based Network Time Series Predictor with Operator Preferences in Natural Language.* IEEE Wireless Communications Letters (accepted). [arXiv:2512.05721](https://arxiv.org/abs/2512.05721)
