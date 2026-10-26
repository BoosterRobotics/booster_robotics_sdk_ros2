cmake_minimum_required(VERSION 3.8)
project(booster_interface)
if(CMAKE_COMPILER_IS_GNUCXX OR CMAKE_CXX_COMPILER_ID MATCHES "Clang")
  add_compile_options(-Wall -Wextra -Wpedantic)
endif()

# 查找依赖
find_package(ament_cmake REQUIRED)
find_package(rclcpp REQUIRED)
find_package(geometry_msgs REQUIRED)
find_package(rosidl_default_generators REQUIRED)
find_package(std_msgs REQUIRED)
find_package(builtin_interfaces REQUIRED)

# 生成消息文件
rosidl_generate_interfaces(${PROJECT_NAME}
  "msg/AsrChunk.msg"
  "msg/BatteryState.msg"
  "msg/BoosterApiReqMsg.msg"
  "msg/BoosterApiRespMsg.msg"
  "msg/ButtonEventMsg.msg"
  "msg/MotorState.msg"
  "msg/MotorCmd.msg"
  "msg/LowCmd.msg"
  "msg/ImuState.msg"
  "msg/LowState.msg"
  "msg/RawBytesMsg.msg"
  "msg/Odometer.msg"
  "msg/FallDownState.msg"
  "msg/GaitSpeedLimitsMsg.msg"
  "msg/RemoteControllerState.msg"
  "msg/HandActionStatus.msg"
  "msg/HandCommand.msg"
  "msg/HandDdsMsg.msg"
  "msg/HandParam.msg"
  "msg/HandReplyData.msg"
  "msg/HandReplyParam.msg"
  "msg/HandTouchData.msg"
  "msg/HandTouchParam.msg"
  "msg/LightControlMsg.msg"
  "msg/LightPixel.msg"
  "msg/GlobalPoseWithState.msg"
  "msg/PoseTarget.msg"
  "msg/ProneBodyControlStatus.msg"
  "msg/RobocupBehaviorStatus.msg"
  "msg/RobotDdsBatteryStatus.msg"
  "msg/RobotDdsImuStatus.msg"
  "msg/RobotDdsJointStatus.msg"
  "msg/RobotProcessState.msg"
  "msg/RobotProcessStateMsg.msg"
  "msg/RobotStatesMsg.msg"
  "msg/RobotStatusDdsMsg.msg"
  "msg/RobotReplayTrajID.msg"
  "msg/TrainedTrajStatus.msg"
  "msg/Subtitle.msg"
  "srv/RpcService.srv"
  "srv/AgentService.srv"
  DEPENDENCIES geometry_msgs std_msgs builtin_interfaces
)

include("${CMAKE_CURRENT_SOURCE_DIR}/../.workflow/project-defined.cmake")

# 安装头文件
install(DIRECTORY include/
        DESTINATION include/
)

macro(default_install_none)
endmacro()

macro(custom_install_env)
  install(DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}/include/ DESTINATION ${CMAKE_INSTALL_PREFIX}/include)
endmacro()

set(CUSTOM_VAR_NO_LINK "1")
set(CUSTOM_VAR_LIB_BINARY_INSTALL "1")
closure_import_install_project(default_install_none custom_install_env)


# 导出依赖
ament_export_dependencies(geometry_msgs std_msgs rosidl_default_runtime)
ament_export_include_directories(include)

ament_package()
