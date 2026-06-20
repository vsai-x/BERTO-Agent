"""
agent_solution.py

SOLUTION -- only open after attempting agent_exercise.py yourself.
"""

import json
from berto_mock import call_berto, OPERATOR_PROMPTS

CONSERVATIVE_IDX = 0
MAX_IDX = len(OPERATOR_PROMPTS) - 1  # 4


def run_hard_constraint_agent(
    cell_pair_ids: list[str],
    efficiency_factors: dict[str, float],
    target_savings_w: float,
    hard_loss_threshold_pct: float,
    max_rounds: int = 20,
) -> dict:
    # TODO 1: lazy cache -- only ever call_berto() once per (pair, idx)
    cache = {}
    call_count = 0

    def get_point(pid: str, idx: int) -> dict:
        nonlocal call_count
        key = (pid, idx)
        if key not in cache:
            result = call_berto(pid, OPERATOR_PROMPTS[idx], efficiency_factor=efficiency_factors[pid])
            cache[key] = result
            call_count += 1
        return cache[key]

    # TODO 2: init state
    current_idx = {pid: CONSERVATIVE_IDX for pid in cell_pair_ids}
    locked = set()

    # Bug fix: the hard constraint must also hold at the STARTING point.
    # A pair whose most conservative setting already exceeds the threshold
    # can never satisfy a hard constraint at any level (loss only increases
    # as the prompt gets more aggressive) -- exclude it up front rather
    # than silently starting it in violation.
    infeasible_from_start = []
    for pid in cell_pair_ids:
        baseline_point = get_point(pid, CONSERVATIVE_IDX)
        if baseline_point["predicted_throughput_loss_pct"] > hard_loss_threshold_pct:
            locked.add(pid)
            infeasible_from_start.append(pid)

    def total_savings() -> float:
        total = 0.0
        for pid in cell_pair_ids:
            baseline_w = get_point(pid, CONSERVATIVE_IDX)["predicted_power_savings_w"]
            current_w = get_point(pid, current_idx[pid])["predicted_power_savings_w"]
            total += (current_w - baseline_w)
        return total

    converged = False

    # TODO 3: round-robin loop
    for round_num in range(max_rounds):
        if len(locked) == len(cell_pair_ids):
            break  # everyone locked, no point continuing

        for pid in cell_pair_ids:
            if pid in locked:
                continue

            if current_idx[pid] >= MAX_IDX:
                locked.add(pid)
                continue

            next_idx = current_idx[pid] + 1
            next_point = get_point(pid, next_idx)

            if next_point["predicted_throughput_loss_pct"] > hard_loss_threshold_pct:
                # Escalating would violate the HARD constraint -- lock here, permanently.
                locked.add(pid)
                continue
            else:
                current_idx[pid] = next_idx

            if total_savings() >= target_savings_w:
                converged = True
                break

        if converged:
            break

    achieved = total_savings()
    final_assignment = {pid: OPERATOR_PROMPTS[current_idx[pid]] for pid in cell_pair_ids}

    return {
        "converged": converged,
        "achieved_savings_w": round(achieved, 2),
        "target_savings_w": target_savings_w,
        "berto_calls_made": call_count,
        "final_assignment": final_assignment,
        "locked_pairs": sorted(locked),
        "infeasible_from_start": infeasible_from_start,
    }


if __name__ == "__main__":
    cell_pairs = [f"pair_{i:02d}" for i in range(8)]
    efficiency = {
        "pair_00": 1.8, "pair_01": 0.6, "pair_02": 1.2, "pair_03": 0.4,
        "pair_04": 2.1, "pair_05": 0.9, "pair_06": 1.5, "pair_07": 0.7,
    }

    outcome = run_hard_constraint_agent(
        cell_pair_ids=cell_pairs,
        efficiency_factors=efficiency,
        target_savings_w=400.0,
        hard_loss_threshold_pct=0.03,
    )
    print(json.dumps(outcome, indent=2))

    print("\n--- Talking points for the interview ---")
    print("1. HARD vs SOFT constraint changes the algorithm shape, not just")
    print("   a parameter: soft (greedy) optimizes a ratio and tolerates")
    print("   violations; hard requires per-step admission control -- you")
    print("   check feasibility BEFORE committing to a step, and a pair")
    print("   that hits its ceiling is permanently excluded, even if the")
    print("   network-wide target ends up unreachable as a result.")
    print("2. Round-robin vs greedy is a fairness/simplicity tradeoff --")
    print("   round-robin is easier to reason about and explain (each pair")
    print("   gets an equal chance to contribute before any pair races")
    print("   ahead), at the cost of being less call-efficient toward the")
    print("   target than always picking the single best ratio.")
    print("3. Lazy + cached querying: berto_calls_made is reported")
    print("   explicitly -- compare this against the naive upfront 5xN")
    print("   (=40 for 8 pairs) approach to show the real efficiency gain.")
    print("4. Honest infeasibility: if every pair locks before the target")
    print("   is hit, converged=False with the achieved total and the full")
    print("   list of locked pairs -- you can show EXACTLY why the target")
    print("   couldn't be met, which is valuable for an operator to see.")
