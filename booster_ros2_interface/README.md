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
