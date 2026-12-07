# booster_ros2_interface

## Group-control messages

`PoseTarget` carries ten waypoints and their execution schedule. The final
`uint8 motion_mode` field selects the PosTrack policy: `0` is WALK and `1` is
RUN. Motion normalizes unknown values to WALK. The separate `protocol_version`
field retains the command version; Motion supports versions 6 through 9.

`GlobalPoseWithState` retains the competition branch's five fields:
`std_msgs/Header header`,
`geometry_msgs/Pose global_pose`, `odom_state`, `relocalization_state`, and
`builtin_interfaces/Time localization_stamp`, in that order. The localization
timestamp is preserved independently of the message header timestamp.

The C++ SDK retains its existing `geometry_msgs/PoseStamped global_pose`,
`odom_state`, and `relocalization_state` definition. This change only aligns
`PoseTarget`; it does not establish compatibility between the two
`GlobalPoseWithState` definitions.

## Gait speed limit notifications

`booster_interface/msg/GaitSpeedLimitsMsg` matches the SDK's
`GaitSpeedLimitsMsg` broadcast definition, with fields in this order:

| Field | ROS2 type | Meaning |
| --- | --- | --- |
| `gait_type` | `int32` | Target gait: standard T2 main AMP `0`, lower-body AMP `4`; T2 Hand supports only `4`. |
| `forward` | `float64` | Forward command limit in m/s. |
| `backward` | `float64` | Backward command limit as a nonnegative magnitude in m/s, independent of forward. |
| `lateral` | `float64` | Nonnegative command limit shared by both lateral directions, in m/s. |
| `yaw` | `float64` | Nonnegative command limit shared by both turning directions, in rad/s. |

Motion publishes on `rt/gait_speed_limits`, or
`rt/<robot_name>/gait_speed_limits` for a named robot, using reliable DDS.
With the normal ROS2 DDS topic prefix, subscribe to `/gait_speed_limits` or
`/<robot_name>/gait_speed_limits` with reliable QoS.
Notifications contain the current effective limits and are emitted only when
their numeric values change; there is no startup or periodic notification.
Query `GetGaitSpeedLimits` for the initial state. Publishing this message does
not configure the limits; use `SetGaitSpeedLimits` or `ResetGaitSpeedLimits`.

## Validation

Compare `PoseTarget`'s 25 fields, including their types, order and array lengths,
against a companion SDK checkout:

```sh
python3 booster_ros2_interface/test/check_sdk_message_contract.py \
  --sdk-root /path/to/booster_robotics_sdk
```

This static check covers only `PoseTarget`. It does not check
`GlobalPoseWithState` or nested standard messages, and does not replace ROS2
interface generation or live ROS2/SDK DDS discovery and delivery tests.

In a ROS2 Humble environment, build the interface package with:

```sh
colcon build --base-paths booster_ros2_interface --packages-select booster_interface
```
