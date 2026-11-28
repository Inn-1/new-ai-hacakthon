"""
site_config.py - every assumption about the construction site, in one place.

The STRIPE brief gives us a few facts (100 kVA generator, 60 kWh battery,
24 rooftop panels, a mobile solar trailer, the list of machines, "four trips
in seven months", month 7 of an 18-month build). Everything else in this file
is an ASSUMPTION. Each one has a comment saying why we chose it, so that no
number in the simulator is a "magic number". These are also listed in the
three-page document.

Units: kVA = apparent power, kW = real power, kWh = energy, s = seconds.
"""

# ---------------------------------------------------------------------------
# Where and when the site is
# ---------------------------------------------------------------------------
SITE_NAME = "Toronto test site"
# ASSUMPTION: the brief never says where the site is. We picked Toronto (our
# home city) so the weather is real: cold dark winters, hot summers.
LATITUDE = 43.6532
LONGITUDE = -79.3832
TIMEZONE = "America/Toronto"

# 18-month build. Month 1 starts on 1 June 2024, so "month 7" (where the
# brief says the site is now) is December 2024 - cold, dark and heating-heavy.
BUILD_START = "2024-06-01"
BUILD_END = "2025-11-30"          # last day of month 18

# Time-based split (never random): the model is tested on months it never saw.
TRAIN_MONTHS = range(1, 13)       # months 1-12
VAL_MONTHS = range(13, 16)        # months 13-15 (used to pick the model and threshold)
TEST_MONTHS = range(16, 19)       # months 16-18 (touched once, at the end)

# ---------------------------------------------------------------------------
# Generator (fact from brief: 100 kVA prime-rated)
# ---------------------------------------------------------------------------
GEN_RATED_KVA = 100.0
GEN_POWER_FACTOR = 0.8            # standard rating PF for diesel gensets -> 80 kW
# Light load = below 30 % of rating. The brief says running lightly loaded for
# long periods causes wet stacking; 30 % is the figure generator makers
# commonly quote as the minimum recommended load.
LIGHT_LOAD_FRACTION = 0.30
HEAVY_LOAD_FRACTION = 0.60        # above this, carbon gets burned off ("burn-off")
# Steady overload: a prime-rated set can carry about 10 % overload briefly.
OVERLOAD_TRIP_FRACTION = 1.10
# Engine condition between services (our ASSUMPTION, effect size NOT measured):
# condition 1.0 = freshly serviced. Long periods of light-load running (wet
# stacking) slowly lower it, heavy running restores a little, and a service
# every 4 weeks resets it. It can lower surge capability by at most 15 %.
# We deliberately keep this effect small and do NOT present it as a finding:
# we wrote it into the simulator, so the model "discovering" it would prove
# nothing. The model never sees condition directly - only the hour meter
# (hours since service) and light-load hours, which a site could log.
HEALTH_LOSS_PER_LIGHT_HOUR = 0.0004
HEALTH_GAIN_PER_HEAVY_HOUR = 0.004
HEALTH_FLOOR = 0.85
SERVICE_INTERVAL_DAYS = 28
# No temperature derating: we could not cite a manufacturer derating curve for
# this generator, so we leave it out rather than invent a percentage.
# Transient capability: how many kVA of combined (existing + surge) demand the
# generator can absorb for a few seconds before voltage/frequency dip trips it.
# Its value is NOT guessed - simulator.calibrate() sets it so that the site's
# normal routine produces 4 trips in months 1-7, the one number the brief gives
# us ("scenario-rate calibration"). This is NOT validation against real trips:
# we do not know when the 4 real trips happened or what caused them.
GEN_TRANSIENT_KVA_GUESS = 190.0

# ---------------------------------------------------------------------------
# Battery and inverter (fact: 60 kWh lithium)
# ---------------------------------------------------------------------------
BATTERY_KWH = 60.0
# 60 kWh says nothing about instantaneous power. We assume a 30 kW inverter
# that can briefly push ~40 kVA to help the generator during a surge, but only
# when the battery has charge. Below 15 % state of charge it gives no help.
INVERTER_SURGE_KVA = 40.0
SOC_NO_HELP = 15.0                # % - no surge help below this
SOC_FULL_HELP = 40.0              # % - full surge help above this
INVERTER_RESPONDS_PROB = 0.90     # hidden: sometimes the inverter is in a mode where it doesn't help
EVENING_DISCHARGE_KW = 4.0        # battery runs office/lights 17:00-22:00
GEN_CHARGES_BATTERY_PROB = 0.10   # brief: "charges from the generator when someone remembers"

# ---------------------------------------------------------------------------
# Solar (fact: 24 rooftop panels + a mobile trailer)
# ---------------------------------------------------------------------------
ROOF_KWP = 24 * 0.40              # 24 panels x 400 W (a typical modern panel)
TRAILER_KWP = 6.0                 # assumed size of a towable solar trailer
PERFORMANCE_RATIO = 0.80          # inverter/cable/heat losses, typical 0.75-0.85
TRAILER_SHADED_FRACTION_PER_MONTH = 0.02   # structure grows, trailer shaded more often
DUST_LOSS_PER_DRY_DAY = 0.002     # 0.2 % output lost per dry day (brief: panels never cleaned)
DUST_FLOOR = 0.80
RAIN_CLEANS_MM = 5.0              # a day with >5 mm of rain washes most dust off
SOLAR_DIRECT_USE = 0.40           # share of solar that feeds loads directly (cuts generator load)

# ---------------------------------------------------------------------------
# Machines that START (motors with a startup surge)
#   run_kva     running load
#   start_mult  starting kVA / running kVA. Direct-on-line motors draw about
#               6x full-load current when starting (Cummins and most motor
#               references quote 6-8x). Star-delta and soft starters cut that
#               to roughly 2.5-3.5x. Inverter welders draw little extra.
#   tau_s       how fast the surge dies away (seconds) - bigger motors and
#               heavier loads take longer to come up to speed.
# ---------------------------------------------------------------------------
MACHINES = {
    "tower_crane":   {"label": "Tower crane",           "run_kva": 30.0, "start_mult": 3.0, "method": "star-delta",     "tau_s": 4.0, "critical": False},
    "concrete_pump": {"label": "Concrete pump",         "run_kva": 40.0, "start_mult": 2.5, "method": "soft starter",   "tau_s": 6.0, "critical": True},
    "compressor":    {"label": "Air compressor",        "run_kva": 15.0, "start_mult": 6.5, "method": "direct-on-line", "tau_s": 3.0, "critical": False},
    "hoist":         {"label": "Materials hoist",       "run_kva": 11.0, "start_mult": 6.0, "method": "direct-on-line", "tau_s": 2.0, "critical": False},
    "dewater_1":     {"label": "Dewatering pump 1",     "run_kva": 5.5,  "start_mult": 6.0, "method": "direct-on-line", "tau_s": 1.5, "critical": False},
    "dewater_2":     {"label": "Dewatering pump 2",     "run_kva": 5.5,  "start_mult": 6.0, "method": "direct-on-line", "tau_s": 1.5, "critical": False},
    "welder":        {"label": "Welding set",           "run_kva": 12.0, "start_mult": 1.6, "method": "inverter",       "tau_s": 1.0, "critical": False},
    "workshop":      {"label": "Workshop & power tools","run_kva": 8.0,  "start_mult": 2.5, "method": "mixed",          "tau_s": 1.0, "critical": False},
}
MACHINE_NAMES = list(MACHINES.keys())


def nameplate_start_kva(machine: str) -> float:
    """Starting kVA you would read off a spec sheet (no hidden factors)."""
    m = MACHINES[machine]
    return m["run_kva"] * m["start_mult"]


# ---------------------------------------------------------------------------
# Background loads (no big startup surge) - all from the brief's load table
# ---------------------------------------------------------------------------
CCTV_KVA = 0.5                    # "24 hours, tiny load"
OFFICE_BASE_KVA = 5.0             # office + welfare cabins (lights, kettles, PCs) in work hours
OFFICE_NIGHT_KVA = 1.0            # fridge, standby
HEATING_KVA_PER_C = 0.6           # extra kVA per degree below 10 C ...
HEATING_MAX_KVA = 15.0            # ... up to this
HEATING_START_C = 10.0
DRYING_ROOM_KVA = 4.0             # drying room heater, overnight in cold months
FLOODLIGHTS_KVA = 6.0             # "dusk to shift end"
CHARGING_KVA_MONTH1 = 3.0         # overnight plant charging ...
CHARGING_KVA_GROWTH = 1.0         # ... "growing every month" (+1 kVA per build month)

WORK_START_H = 7.0                # shift 07:00 - 17:30, Monday to Friday
WORK_END_H = 17.5
LUNCH_START_H = 12.0
LUNCH_END_H = 12.5


def background_kva(hour: float, temp_c: float, radiation_wm2: float,
                   build_month: int, is_workday: bool) -> float:
    """Non-motor load at a given hour. Shared by the simulator AND the app,
    so the app estimates load exactly the way the site's loads are modelled."""
    working = is_workday and WORK_START_H <= hour < WORK_END_H
    kva = CCTV_KVA
    kva += OFFICE_BASE_KVA if working else OFFICE_NIGHT_KVA
    cold = max(0.0, HEATING_START_C - temp_c)
    heating = min(HEATING_MAX_KVA, HEATING_KVA_PER_C * cold)
    kva += heating if working else 0.5 * heating        # heaters turned down at night
    if not working and temp_c < 8.0:
        kva += DRYING_ROOM_KVA
    # Floodlights when it is dark during the shift (winter mornings/afternoons)
    if working and radiation_wm2 < 20.0:
        kva += FLOODLIGHTS_KVA
    # Overnight charging of electric plant, growing each month
    if hour >= 18.0 or hour < 6.0:
        kva += CHARGING_KVA_MONTH1 + CHARGING_KVA_GROWTH * (build_month - 1)
    return kva


# ---------------------------------------------------------------------------
# Cost assumptions used by the metric
# ---------------------------------------------------------------------------
# Brief: "each trip costs an hour of site-wide downtime and a crew standing around".
TRIP_DOWNTIME_MIN = 60.0
# A false alarm makes someone wait or re-order startups. We assume ~2 minutes.
FALSE_ALARM_COST_MIN = 2.0
