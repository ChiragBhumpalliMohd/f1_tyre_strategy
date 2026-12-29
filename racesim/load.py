"""Step 1: read one race file into the standard lap table.

This is the only file that knows what the raw data looks like. If the data
source changes later, this is the only file that has to change with it.
"""

# The standard lap table has one row per driver per lap, with these columns.
# clean.py adds one more column later, called label.
LAP_COLUMNS = [
    "driver",          # three letter code, such as ANT
    "lap",             # lap number, starting at 1
    "lap_time_s",      # lap time in seconds
    "compound",        # SOFT, MEDIUM or HARD
    "tyre_age",        # laps driven on this set of tyres, counting this lap
    "stint",           # 1 until the first stop, then 2, and so on
    "is_in_lap",       # True if the driver entered the pits on this lap
    "is_out_lap",      # True if the driver left the pits on this lap
    "track_status",    # text codes: 1 is clear, 6 is virtual safety car
    "session_time_s",  # clock time when the lap ended, in seconds
]


def load_laps(raw_path):
    """Read the raw race file at raw_path and return the standard lap table.

    The raw names you need, and what they mean:

        drv     driver
        lap     lap number
        time    lap time
        life    tyre age
        stint   stint number
        pin     clock time of entering the pits, or the text "None"
        pout    clock time of leaving the pits, or the text "None"
        status  track status
        sesT    clock time when the lap ended

    compound already has the right name.
    """
    # Your first task. Run pytest after each change and watch tests turn green.
    #
    # Hint 1: the file is a set of long lists, one per column, all the same
    # length. Which pandas object is built from exactly that shape?
    #
    # Stuck on a later test? racesim/README.md has one hint for each.
    raise NotImplementedError("load_laps is yours to write")
