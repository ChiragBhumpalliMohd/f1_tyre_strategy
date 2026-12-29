"""The lap time formula, and nothing else.

This file never reads files. It takes numbers and returns a lap time.
"""


def lap_time(base_pace, fuel_per_lap, laps_left, compound_offset,
             wear_rate, tyre_age, pit_loss=0.0):
    """Return one lap time in seconds.

    lap time = base pace
             + fuel per lap × laps left
             + compound offset
             + wear rate × tyre age
             + pit loss, if stopping
    """
    raise NotImplementedError("model.py comes after clean.py")
