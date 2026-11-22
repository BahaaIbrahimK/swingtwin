"""Python replicas of the Crazyflie firmware (release 2026.08, commit 54f31e2) code paths that
shape the closed-loop behaviour: the 2-pole low-pass filter, the generic PID, the PID
controller cascade, and the power distribution / battery compensation / DShot output.

Each replica follows the C source line by line (see ``docs/firmware_facts.md`` for links).
Differences are deliberate and listed in each module (e.g. float64 instead of float32).
"""
