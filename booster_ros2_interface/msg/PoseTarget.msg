uint8 protocol_version
uint8 waypoint_count
uint32 frame_seq
uint32 server_time_ms
uint32 stream_id
uint32 schedule_epoch
uint64 execute_at_unix_ns
uint32 waypoint_interval_ms

bool enabled
bool planning_valid
bool perception_ok
bool stand_flag

float64 robot_pos_x
float64 robot_pos_y
float64 robot_yaw

float64[10] x
float64[10] y
float64[10] yaw
float64[10] world_vel_x
float64[10] world_vel_y
float64[10] vyaw
float64[10] goal_x
float64[10] goal_y
float64[10] goal_yaw

# PosTrack policy selected by Stage: 0 = WALK, 1 = RUN.
# Motion normalizes unknown values to WALK.
uint8 motion_mode
