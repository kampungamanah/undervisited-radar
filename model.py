"""The fitted ranking model: one logistic probability per game.

Weights, feature means and scales below were fitted on the twelve public
practice snapshots that ship with the bounty kit (2,325 eligible games,
68 of which broke out), with L2 regularisation, and checked by leaving
one snapshot out at a time.  The probability is the model's estimate
that the game passes 100,000 visits within 30 days of the snapshot.
"""

import math

# Feature order is the order game_features() returns them in features.py.
WEIGHTS = [
    0.6211, 0.3693, 0.2467, -0.0761, 0.0685, 0.7056, 0.5095, -1.1159,
    -0.5417, 0.1718, 0.4176, -1.1855, 1.1071, 0.314, -0.601, -0.0871,
    0.15, 0.8197, 0.0887, -0.3189, -0.8838, -0.4232, -0.3503, 0.1519,
    -0.3278, 0.7491, -0.3289, -0.1827, -0.4424, -0.0619, 0.1568, 0.4206,
]
BIAS = -6.0151
MEANS = [
    2.0465, 3.5005, 0.1498, 0.1436, 0.4966, 0.5247, 1.388, 1.5516,
    0.8523, -1.0669, -1.0089, 1.159, 0.6167, 0.4669, 1.4477, 0.0838,
    0.0229, -0.1127, 2.0085, 0.2563, 1.9811, 0.1594, -0.0063, -1.0417,
    0.3902, 1.4911, 0.4545, 0.246, 0.0866, 0.1652, 3.4942, 0.0285,
]
SCALES = [
    0.6715, 0.5711, 0.8568, 1.2471, 1.4281, 0.2985, 0.7675, 0.6869,
    0.2877, 0.6424, 0.7233, 1.6985, 1.8564, 0.1813, 0.6857, 0.5131,
    0.133, 1.8509, 0.6524, 0.4366, 0.6759, 0.8848, 0.8744, 0.678,
    0.3366, 0.8519, 1.315, 0.2552, 0.0834, 0.3713, 0.031, 0.1178,
]


def breakout_probability(features):
    """Logistic probability that this game breaks out within 30 days."""
    score = BIAS
    for weight, mean, scale, value in zip(WEIGHTS, MEANS, SCALES, features):
        score += weight * (value - mean) / scale
    score = max(-30.0, min(30.0, score))
    return 1.0 / (1.0 + math.exp(-score))
