# Effective command limits; published when the numeric limits change.
# Standard T2: 0 = main AMP, 4 = lower-body AMP. T2 Hand: 4 only.
int32 gait_type
# Nonnegative limits. Forward and backward are independent magnitudes (m/s).
float64 forward
float64 backward
# Shared magnitude for both lateral directions (m/s).
float64 lateral
# Shared magnitude for both turning directions (rad/s).
float64 yaw
