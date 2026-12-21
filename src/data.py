"""Synthetic payment-like records for an educational classification demo."""

from __future__ import annotations

import numpy as np
import pandas as pd

FEATURES = [
    "amount",
    "account_age_days",
    "hour",
    "device_mismatch",
    "country_mismatch",
    "card_present",
    "channel",
]
TARGET = "elevated_risk"


def make_dataset(n_rows: int = 6000, random_state: int = 197) -> pd.DataFrame:
    """Return deterministic, invented records; no real customer data is used."""
    if n_rows < 500:
        raise ValueError("n_rows must be at least 500 for a useful demo")
    rng = np.random.default_rng(random_state)
    amount = np.clip(rng.lognormal(mean=3.4, sigma=1.0, size=n_rows), 1, 5000)
    account_age_days = np.clip(rng.gamma(shape=2.0, scale=180.0, size=n_rows), 1, 4000)
    hour = rng.integers(0, 24, size=n_rows)
    device_mismatch = rng.binomial(1, 0.12, size=n_rows)
    country_mismatch = rng.binomial(1, 0.07, size=n_rows)
    card_present = rng.binomial(1, 0.35, size=n_rows)
    channel = rng.choice(["web", "mobile", "in_person"], size=n_rows, p=[0.40, 0.45, 0.15])

    # An invented probability rule creates learnable but imperfect labels.
    log_odds = (
        -4.0
        + 0.00032 * amount
        + 0.65 * (account_age_days < 30)
        + 0.9 * device_mismatch
        + 1.1 * country_mismatch
        + 0.55 * ((hour <= 4) | (hour >= 23))
        + 0.2 * (channel == "web")
        - 0.15 * card_present
    )
    probability = 1.0 / (1.0 + np.exp(-log_odds))
    label = rng.binomial(1, probability)
    return pd.DataFrame(
        {
            "amount": amount.round(2),
            "account_age_days": account_age_days.round().astype(int),
            "hour": hour,
            "device_mismatch": device_mismatch,
            "country_mismatch": country_mismatch,
            "card_present": card_present,
            "channel": channel,
            TARGET: label,
        }
    )
