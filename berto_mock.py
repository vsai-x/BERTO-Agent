"""
berto_mock.py

Realistic stand-in for the real BERTO model, corrected to match the ACTUAL
paper (arxiv 2512.05721): BERTO does NOT take a continuous preference dial.
It was fine-tuned on exactly 5 discrete operator prompt categories, each
mapped to a fixed Balancing Loss Function q-value:

    "No specific focus"                -> q=1
    "Focus on service quality"         -> q=0.5
    "Focus highly on service quality"  -> q=0.1
    "Focus on power savings"           -> q=5
    "Focus highly on power savings"    -> q=10

Each (prompt, q) choice yields a DIFFERENT, non-continuous power-savings /
throughput-loss tradeoff -- there is no smooth dial between them. This mock
reproduces the SHAPE of that relationship (5 discrete operating points per
cell-pair, not a continuous function) using per-cell-pair variation so a
small simulated network has some pairs that are "cheap" to push toward
power savings and others that aren't -- mirroring how real cells differ
in traffic profile.

Swap call_berto() for a real inference call to your trained model later;
keep the same input/output shape.
"""

import random

# The 5 trained operator prompts, in increasing order of power-savings emphasis.
# This ordering matters for the agent's allocation logic later.
OPERATOR_PROMPTS = [
    "Focus highly on service quality",   # q=0.1 -- most conservative
    "Focus on service quality",          # q=0.5
    "No specific focus",                 # q=1   -- baseline
    "Focus on power savings",            # q=5
    "Focus highly on power savings",     # q=10  -- most aggressive
]

# Base (power_savings_W, throughput_loss_pct) shape per prompt, calibrated
# loosely off the paper's Table III (which reports network-wide aggregates
# across 428 cells) -- here applied per cell-pair with per-pair noise/scaling
# so different cell-pairs have different efficiency profiles.
_BASE_CURVE_W = [-150, -80, 0, 45, 145]      # power savings (negative = MORE power used)
_BASE_CURVE_LOSS_PCT = [0.005, 0.009, 0.012, 0.021, 0.052]


def call_berto(cell_pair_id: str, prompt: str, efficiency_factor: float = 1.0) -> dict:
    """
    Simulated BERTO inference call for ONE cell-pair under ONE operator prompt.

    Args:
        cell_pair_id: identifier for the co-located cell pair, e.g. "pair_03"
        prompt: must be one of OPERATOR_PROMPTS (the 5 trained categories)
        efficiency_factor: per-cell-pair multiplier standing in for the fact
            that real cells have different traffic profiles -- some yield
            more power savings per unit of throughput loss than others.
            (In a real deployment this isn't a free parameter; it would
            emerge from the cell's actual predicted load.)

    Returns:
        dict with predicted_power_savings_w and predicted_throughput_loss_pct
    """
    if prompt not in OPERATOR_PROMPTS:
        raise ValueError(f"Unknown prompt '{prompt}'. Must be one of: {OPERATOR_PROMPTS}")

    idx = OPERATOR_PROMPTS.index(prompt)
    base_savings = _BASE_CURVE_W[idx]
    base_loss = _BASE_CURVE_LOSS_PCT[idx]

    noise_w = random.uniform(-5, 5)
    predicted_power_savings_w = round(base_savings * efficiency_factor + noise_w, 2)
    predicted_throughput_loss_pct = round(max(0.0, base_loss / max(efficiency_factor, 0.1)), 4)

    return {
        "cell_pair_id": cell_pair_id,
        "prompt": prompt,
        "predicted_power_savings_w": predicted_power_savings_w,
        "predicted_throughput_loss_pct": predicted_throughput_loss_pct,
    }


"""
TO SWAP IN YOUR REAL MODEL LATER:

def call_berto(cell_pair_id: str, prompt: str, ...) -> dict:
    # 1. Look up the cell-pair's recent traffic history (x_{t-h:t-1}, mu, sigma)
    # 2. Construct BERTO's prompt: features + the operator prompt string
    #    appended in natural language, as in Fig. 3 of the paper
    # 3. Run your fine-tuned BERTO forward pass
    # 4. Apply the cell on-off scheme (Section III-E) using the predicted
    #    load to compute actual power savings / throughput loss for this pair
    # 5. Return the same dict shape as above -- agent code needs zero changes
    ...
"""
