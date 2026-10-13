# booster_ros2_interface

## Group-control messages

`PoseTarget` carries ten waypoints and their execution schedule. The final
`uint8 motion_mode` field selects the PosTrack policy: `0` is WALK and `1` is
RUN. Motion normalizes unknown values to WALK. The separate `protocol_version`
field retains the command version; Motion supports versions 6 through 9.

`GlobalPoseWithState` contains `std_msgs/Header header`,
`geometry_msgs/Pose global_pose`, `odom_state`, `relocalization_state`, and
`builtin_interfaces/Time localization_stamp`, in that order. The localization
timestamp is preserved independently of the message header timestamp.

Use matching ROS2 and C++ SDK builds. The aligned SDK changes `global_pose()`
from `PoseStamped` to `Pose`: migrate `global_pose().header()` to `header()` and
`global_pose().pose()` to `global_pose()`. The localization timestamp is available
through `localization_stamp()`. Rebuild dependent applications; this is not an
ABI-compatible update to the previous SDK message class.

## Validation

Compare the field types, order and array lengths against a companion SDK checkout:

```sh
python3 booster_ros2_interface/test/check_sdk_message_contract.py \
  --sdk-root /path/to/booster_robotics_sdk
```

This static check also checks the nested standard message layouts. The SDK's
`test/protocol` regression covers CDR serialization; neither check replaces
ROS2 interface generation or live ROS2/SDK DDS discovery and delivery tests.

In a ROS2 Humble environment, build the interface package with:

```sh
colcon build --base-paths booster_ros2_interface --packages-select booster_interface
```
