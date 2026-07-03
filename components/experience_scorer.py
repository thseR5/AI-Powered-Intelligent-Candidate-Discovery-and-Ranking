"""
Experience Fit Component (HERALD).
Weight: 0.07. Gaussian centred at 7yr (JD says 5-9yr but range not requirement).
"""

import math


def compute_experience_fit(years_of_experience: float) -> float:
    if years_of_experience is None or years_of_experience < 0:
        return 0.0

    ideal, sigma = 7.0, 2.5
    gaussian = math.exp(-((years_of_experience - ideal) ** 2) / (2 * sigma ** 2))

    in_range_bonus = 0.05 if 5 <= years_of_experience <= 9 else 0.0
    penalty = 0.0
    if years_of_experience < 3:
        penalty = 0.20
    elif years_of_experience > 15:
        penalty = 0.10

    return min(gaussian + in_range_bonus - penalty, 1.0)
