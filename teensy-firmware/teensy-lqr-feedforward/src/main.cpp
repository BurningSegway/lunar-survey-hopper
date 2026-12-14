
#include <Arduino.h>
#include <math.h>
#include "ODriveCAN.h"

//MTI includes
#include "xsens_mti.h"      // Main library
#include "xsens_utility.h"  // Needed for quaternion conversion function

#include "telemetry.h"

/* Open-loop feedforward test firmware ------------------------------------------
 * No feedback control. When the robot is detected to be in freefall, a fixed
 * torque profile (FF_PROFILE, 1 s long) is played on all three reaction wheels.
 * Torque stops when the profile ends or when landing is detected, whichever
 * comes first. The telemetry (commanded torque, profile time, attitude, body
 * rates, wheel speeds) is meant for comparing the response with the model.
 */

/* Telemetry channels ----------------------------------------------------------
 * Switchable at runtime from the web dashboard (or a serial monitor, see
 * telemetry.h). The 'enabled' column is the default after boot.
 * To add a print: add an enum entry + table row (same order), then print it in
 * the telemetry block at the end of loop().
 * For model comparison a faster print rate helps: "tlm rate 10".
 */
enum TelemetryChannelId : size_t {
  TLM_IMU_AGE,
  TLM_FF_TORQUE,
  TLM_FLIGHT,
  TLM_EULER,
  TLM_QUAT,
  TLM_ACCEL,
  TLM_GYRO,
  TLM_BUS_VOLTAGE,
  TLM_WHEELS,
  TLM_COUNT
};

TelemetryChannel telemetryChannels[] = {
  // name           variables                                                   enabled
  { "imu_age",      "QuatAgeMs GyroAgeMs",                                      false },
  { "ff_torque",    "FF-tau-x FF-tau-y FF-tau-z FF-t FF-active",                true  },
  { "flight",       "AccelerationMagnitude Airborne",                           true  },
  { "euler",        "Roll Pitch Yaw",                                           false },
  { "quat",         "q-w q-x q-y q-z",                                          true  },
  { "accel",        "AccelX AccelY AccelZ",                                     false },
  { "gyro",         "GyroX GyroY GyroZ",                                        true  },
  { "bus_voltage",  "BusVoltage",                                               false },
  { "wheels",       "odrv0-pos odrv0-vel odrv1-pos odrv1-vel odrv2-pos odrv2-vel", true  },
};
static_assert(sizeof(telemetryChannels) / sizeof(telemetryChannels[0]) == TLM_COUNT,
              "telemetryChannels must have one row per TelemetryChannelId");

// 20 ms = 50 Hz default print rate (changeable at runtime with "tlm rate <ms>")
Telemetry telemetry(telemetryChannels, TLM_COUNT, 20);

//MTI vars
// Cache a copy of IMU data
float    temperature     = 0;       // in degress celcius
uint32_t pressure        = 0;       // in pascals
float    euler_pry[3]    = { 0 };   // -180 to +180 degress
float    acceleration[3] = { 0 };   // in m/s^2
uint32_t lastAccelerationMs = 0;
uint32_t lastAccelerationUs = 0;
uint32_t accelerationSampleCount = 0;

// Attitude quaternion as delivered by the MTi: scalar-first {w, x, y, z}.
float    quaternion_wxyz[4] = { 1.0f, 0.0f, 0.0f, 0.0f };
uint32_t lastQuaternionMs   = 0;
bool     receivedQuaternion = false;

// Body angular rate (rate of turn) in rad/s, sensor frame.
// NOTE: the MTi must be configured to output "Rate of Turn" for this to update.
float    gyro_rad_s[3]   = { 0 };
uint32_t lastGyroMs      = 0;
bool     receivedGyro    = false;

/* Flight detection ------------------------------------------------------------
 *   WAITING_FOR_REST     |a| within REST_ACCEL_MIN..MAX for REST_ARM_MS
 *                        (at boot and after every landing, so a bounce after
 *                        touchdown cannot start a second profile)
 *   WAITING_FOR_FREEFALL |a| <= FREEFALL_ACCEL_THRESHOLD for FREEFALL_DEBOUNCE_MS
 *                        -> feedforward profile starts
 *   FREEFALL             landing detection (same as the LQR firmware)
 *                        -> torque off, back to WAITING_FOR_REST
 */
constexpr float GRAVITY_M_S2 = 9.81f;
constexpr float REST_ACCEL_MIN_M_S2 = 0.85f * GRAVITY_M_S2;
constexpr float REST_ACCEL_MAX_M_S2 = 1.15f * GRAVITY_M_S2;
constexpr uint32_t REST_ARM_MS = 1000;
constexpr float FREEFALL_ACCEL_THRESHOLD_M_S2 = 0.75f * GRAVITY_M_S2;
constexpr uint32_t FREEFALL_DEBOUNCE_MS = 50;
constexpr float LANDING_DECEL_THRESHOLD_M_S2 = GRAVITY_M_S2 / 1.25f;
constexpr float LANDING_ACCEL_THRESHOLD_M_S2 = 1.75f * GRAVITY_M_S2;
constexpr uint32_t LANDING_DEBOUNCE_MS = 30;
constexpr uint32_t ACCELERATION_STALE_TIMEOUT_MS = 100;

enum class FlightState {
  WAITING_FOR_REST,
  WAITING_FOR_FREEFALL,
  FREEFALL
};

FlightState flightState = FlightState::WAITING_FOR_REST;
float accelerationMagnitude = 0.0f;

void setFeedforwardActive(bool active);

/* Feedforward torque profile --------------------------------------------------
 * Body-axis torques u = [tau_x, tau_y, tau_z] [Nm], same convention as the
 * model (torque applied ON the wheel, positive about +body axis). They are
 * mapped to the ODrives with ODRIVE_FOR_AXIS / WHEEL_TORQUE_SIGN below.
 *
 * t = 0 is the moment freefall is confirmed (FREEFALL_DEBOUNCE_MS after |a|
 * first drops below the threshold). Between keyframes the torque is linearly
 * interpolated; two keyframes at the same time make a step. After the last
 * keyframe its value is held. The profile runs until control stops: landing
 * detected or IMU acceleration stale (or the safety timeout below).
 *
 * Current profile: constant step, one value per axis, from freefall until
 * landing: tau_x = +0.35 Nm, tau_y = -0.40 Nm, tau_z = +0.25 Nm.
 */
struct TorqueKeyframe {
  float t_s;
  float tau[3];   // tau_x, tau_y, tau_z [Nm]
};

constexpr TorqueKeyframe FF_PROFILE[] = {
  // t [s]    tau_x    tau_y    tau_z
  { 0.00f, {  0.35f,  -0.40f,   0.25f } },
};

// Safety net only: torque is cut if no landing has been detected this long
// after freefall (e.g. the robot was caught softly). 0 = no timeout.
constexpr float FF_SAFETY_TIMEOUT_S = 5.0f;
constexpr size_t FF_PROFILE_LENGTH = sizeof(FF_PROFILE) / sizeof(FF_PROFILE[0]);

// Hard torque limit per axis [Nm]; the profile is clamped to this.
constexpr float TAU_MAX_NM = 0.49f;

constexpr bool ffProfileIsValid() {
  if (FF_PROFILE_LENGTH < 1 || FF_PROFILE[0].t_s != 0.0f) return false;
  for (size_t k = 1; k < FF_PROFILE_LENGTH; ++k) {
    if (FF_PROFILE[k].t_s < FF_PROFILE[k - 1].t_s) return false;
  }
  return true;
}
static_assert(ffProfileIsValid(),
              "FF_PROFILE must start at t = 0 and have non-decreasing times");

// Torque command period (100 Hz).
constexpr uint32_t FF_COMMAND_PERIOD_US = 10000;

// Map model torque axes to ODrives (odrv0 = z, odrv1 = x, odrv2 = y), and the
// sign between the model's tau and a positive ODrive torque command.
//
// The IMU frame is the robot body frame. The sign is the direction of each
// wheel's positive ODrive rotation relative to that frame:
//   +1 = along the POSITIVE body axis, -1 = along the NEGATIVE body axis.
// Wheel mounting: x wheel -> -x, y wheel -> +y, z wheel -> -z.
constexpr size_t TAU_X = 0, TAU_Y = 1, TAU_Z = 2;
constexpr size_t ODRIVE_FOR_AXIS[3]   = { 1, 2, 0 };
constexpr float  WHEEL_TORQUE_SIGN[3] = { -1.0f, 1.0f, -1.0f };

// Per-axis enable {x, y, z}. Disabled axes get zero torque.
constexpr bool   FF_AXIS_ENABLED[3]   = { true, true, true };

bool     feedforwardActive  = false;   // profile is being played
uint32_t feedforwardStartUs = 0;
float    feedforwardTimeS   = 0.0f;    // profile time of the last command
float    ff_torque[3]       = { 0 };   // commanded model-frame tau_x, tau_y, tau_z after clamping
bool     forceTorqueCommand = false;   // send the first command right away

// Profile value at time t (linear interpolation, last value held, zero for t < 0).
void evaluateFeedforwardProfile(float t, float tau[3]) {
  for (size_t axis = 0; axis < 3; ++axis) tau[axis] = 0.0f;
  if (t < 0.0f) return;

  // First keyframe strictly after t; interpolate from the one before it.
  for (size_t k = 1; k < FF_PROFILE_LENGTH; ++k) {
    if (t < FF_PROFILE[k].t_s) {
      const TorqueKeyframe& a = FF_PROFILE[k - 1];
      const TorqueKeyframe& b = FF_PROFILE[k];
      const float s = (t - a.t_s) / (b.t_s - a.t_s);   // b.t_s > t >= a.t_s
      for (size_t axis = 0; axis < 3; ++axis) {
        tau[axis] = a.tau[axis] + s * (b.tau[axis] - a.tau[axis]);
      }
      return;
    }
  }
  // Past the last keyframe: hold its value until control stops.
  for (size_t axis = 0; axis < 3; ++axis) {
    tau[axis] = FF_PROFILE[FF_PROFILE_LENGTH - 1].tau[axis];
  }
}

void updateFlightState(uint32_t now) {
  static uint32_t processedSampleCount = 0;
  static float previousAccelerationMagnitude = 0.0f;
  static bool hasPreviousAccelerationSample = false;
  static uint32_t restCandidateSince = 0;
  static bool restCandidateActive = false;
  static uint32_t freefallCandidateSince = 0;
  static bool freefallCandidateActive = false;
  static uint32_t landingCandidateSince = 0;
  static bool landingCandidateActive = false;
  static bool landingDecelerationCandidateActive = false;

  if (accelerationSampleCount == 0 ||
      (uint32_t)(now - lastAccelerationMs) > ACCELERATION_STALE_TIMEOUT_MS) {
    processedSampleCount = accelerationSampleCount;
    hasPreviousAccelerationSample = false;
    restCandidateActive = false;
    freefallCandidateActive = false;

    if (flightState != FlightState::WAITING_FOR_REST) {
      const bool wasFreefall = flightState == FlightState::FREEFALL;
      flightState = FlightState::WAITING_FOR_REST;
      landingCandidateActive = false;
      landingDecelerationCandidateActive = false;
      if (wasFreefall) setFeedforwardActive(false);
      Serial.println("IMU acceleration stale; feedforward disarmed");
    }
    return;
  }

  if (processedSampleCount == accelerationSampleCount) {
    return;
  }
  processedSampleCount = accelerationSampleCount;

  accelerationMagnitude = sqrtf(
      acceleration[0] * acceleration[0] +
      acceleration[1] * acceleration[1] +
      acceleration[2] * acceleration[2]);
  const uint32_t sampleMs = lastAccelerationMs;

  switch (flightState) {
    case FlightState::WAITING_FOR_REST:
      if (accelerationMagnitude >= REST_ACCEL_MIN_M_S2 &&
          accelerationMagnitude <= REST_ACCEL_MAX_M_S2) {
        if (!restCandidateActive) {
          restCandidateSince = sampleMs;
          restCandidateActive = true;
        } else if ((uint32_t)(sampleMs - restCandidateSince) >= REST_ARM_MS) {
          flightState = FlightState::WAITING_FOR_FREEFALL;
          restCandidateActive = false;
          freefallCandidateActive = false;
          Serial.println("At rest; armed, waiting for freefall");
        }
      } else {
        restCandidateActive = false;
      }
      break;

    case FlightState::WAITING_FOR_FREEFALL:
      if (accelerationMagnitude <= FREEFALL_ACCEL_THRESHOLD_M_S2) {
        if (!freefallCandidateActive) {
          freefallCandidateSince = sampleMs;
          freefallCandidateActive = true;
        } else if ((uint32_t)(sampleMs - freefallCandidateSince) >=
                   FREEFALL_DEBOUNCE_MS) {
          flightState = FlightState::FREEFALL;
          freefallCandidateActive = false;
          landingCandidateActive = false;
          landingDecelerationCandidateActive = false;
          setFeedforwardActive(true);
          Serial.println("Freefall detected; feedforward profile started");
        }
      } else {
        freefallCandidateActive = false;
      }
      break;

    case FlightState::FREEFALL:
      if (accelerationMagnitude >= LANDING_ACCEL_THRESHOLD_M_S2) {
        if (landingDecelerationCandidateActive) {
          landingCandidateActive = false;
        }
        landingDecelerationCandidateActive = false;
        if (!landingCandidateActive) {
          landingCandidateSince = sampleMs;
          landingCandidateActive = true;
        } else if ((uint32_t)(sampleMs - landingCandidateSince) >=
                   LANDING_DEBOUNCE_MS) {
          flightState = FlightState::WAITING_FOR_REST;
          landingCandidateActive = false;
          setFeedforwardActive(false);
          Serial.println("Landing detected; feedforward stopped");
        }
      } else if (landingDecelerationCandidateActive &&
                 accelerationMagnitude <= LANDING_DECEL_THRESHOLD_M_S2) {
        if ((uint32_t)(sampleMs - landingCandidateSince) >=
            LANDING_DEBOUNCE_MS) {
          flightState = FlightState::WAITING_FOR_REST;
          landingCandidateActive = false;
          landingDecelerationCandidateActive = false;
          setFeedforwardActive(false);
          Serial.println("Landing detected; feedforward stopped");
        }
      } else if (hasPreviousAccelerationSample &&
                 previousAccelerationMagnitude > GRAVITY_M_S2 &&
                 accelerationMagnitude <= LANDING_DECEL_THRESHOLD_M_S2) {
        landingCandidateSince = sampleMs;
        landingCandidateActive = true;
        landingDecelerationCandidateActive = true;
      } else {
        landingCandidateActive = false;
        landingDecelerationCandidateActive = false;
      }
      break;
  }

  previousAccelerationMagnitude = accelerationMagnitude;
  hasPreviousAccelerationSample = true;
}


// Xsens MTi: the library holds parser state and calls imu_callback()
// (defined at the bottom of this file) for every decoded data field.
void imu_callback( XsensEventFlag_t event, XsensEventData_t *mtdata );
xsens_interface_t imu_interface = XSENS_INTERFACE_RX( &imu_callback );

/* Hardware configuration ----------------------------------------------------*/
// ODrive CAN guide: https://docs.odriverobotics.com/v/latest/guides/arduino-can-guide.html

constexpr uint8_t LOW_VOLTAGE_WARNING_PIN = 5;

// CAN bus baudrate. Must match every device on the bus.
constexpr uint32_t CAN_BAUDRATE = 1000000;

// ODrive CAN node IDs
constexpr uint8_t ODRV0_NODE_ID = 1;
constexpr uint8_t ODRV1_NODE_ID = 2;
constexpr uint8_t ODRV2_NODE_ID = 3;

/* CAN (Teensy 4.1 built-in CAN1 via FlexCAN_T4) -----------------------------*/

#include <FlexCAN_T4.h>
#include "ODriveFlexCAN.hpp"
struct ODriveStatus; // hack to prevent teensy compile error

void onCanMessage(const CanMsg& msg);

FlexCAN_T4<CAN1, RX_SIZE_256, TX_SIZE_16> can_intf;

bool setupCan() {
  can_intf.begin();
  can_intf.setBaudRate(CAN_BAUDRATE);
  can_intf.setMaxMB(16);
  can_intf.enableFIFO();
  can_intf.enableFIFOInterrupt();
  can_intf.onReceive(onCanMessage);
  return true;
}

bool requestBusVoltage() {
  CAN_message_t request = {};
  request.id = (ODRV0_NODE_ID << 5) | Get_Bus_Voltage_Current_msg_t::cmd_id;
  request.flags.remote = true;
  request.len = 0;
  return can_intf.write(request) > 0;
}

/* ODrives -------------------------------------------------------------------*/

ODriveCAN odrv0(wrap_can_intf(can_intf), ODRV0_NODE_ID);
ODriveCAN odrv1(wrap_can_intf(can_intf), ODRV1_NODE_ID);
ODriveCAN odrv2(wrap_can_intf(can_intf), ODRV2_NODE_ID);
ODriveCAN* odrives[] = {&odrv0, &odrv1, &odrv2}; // Make sure all ODriveCAN instances are accounted for here

void commandZeroTorque() {
  for (ODriveCAN* odrive : odrives) {
    odrive->setTorque(0.0f);
  }
  for (float& tau : ff_torque) {
    tau = 0.0f;
  }
}

void setFeedforwardActive(bool active) {
  feedforwardActive = active;
  if (active) {
    feedforwardTimeS = 0.0f;
    feedforwardStartUs = micros();
    forceTorqueCommand = true;
  } else {
    commandZeroTorque();
  }
}

// Plays the profile at the current time and sends it to the wheels.
// Runs until setFeedforwardActive(false) (landing / stale IMU), or the
// safety timeout.
void runFeedforward() {
  feedforwardTimeS = (uint32_t)(micros() - feedforwardStartUs) * 1e-6f;
  if (FF_SAFETY_TIMEOUT_S > 0.0f && feedforwardTimeS >= FF_SAFETY_TIMEOUT_S) {
    feedforwardActive = false;
    commandZeroTorque();
    Serial.println("WARNING: no landing detected; feedforward stopped by safety timeout");
    return;
  }

  float tau[3];
  evaluateFeedforwardProfile(feedforwardTimeS, tau);
  for (size_t axis = 0; axis < 3; ++axis) {
    ff_torque[axis] = FF_AXIS_ENABLED[axis] ? constrain(tau[axis], -TAU_MAX_NM, TAU_MAX_NM) : 0.0f;
    odrives[ODRIVE_FOR_AXIS[axis]]->setTorque(WHEEL_TORQUE_SIGN[axis] * ff_torque[axis]);
  }
}

struct ODriveUserData {
  Heartbeat_msg_t last_heartbeat;
  bool received_heartbeat = false;
  Get_Encoder_Estimates_msg_t last_feedback;
  bool received_feedback = false;
  Get_Bus_Voltage_Current_msg_t last_bus_voltage_current;
  bool received_bus_voltage_current = false;
  uint32_t last_bus_voltage_current_ms = 0;
};

// Keep some application-specific user data for every ODrive.
ODriveUserData odrv0_user_data;
ODriveUserData odrv1_user_data;
ODriveUserData odrv2_user_data;
ODriveUserData* odrive_user_data[] = {
  &odrv0_user_data,
  &odrv1_user_data,
  &odrv2_user_data
};
const char* const odrive_names[] = {"odrv0", "odrv1", "odrv2"};

// Called every time a Heartbeat message arrives from the ODrive
void onHeartbeat(Heartbeat_msg_t& msg, void* user_data) {
  ODriveUserData* odrv_user_data = static_cast<ODriveUserData*>(user_data);
  odrv_user_data->last_heartbeat = msg;
  odrv_user_data->received_heartbeat = true;
}

// Called every time a feedback message arrives from the ODrive
void onFeedback(Get_Encoder_Estimates_msg_t& msg, void* user_data) {
  ODriveUserData* odrv_user_data = static_cast<ODriveUserData*>(user_data);
  odrv_user_data->last_feedback = msg;
  odrv_user_data->received_feedback = true;
}

void onBusVoltageCurrent(Get_Bus_Voltage_Current_msg_t& msg, void* user_data) {
  ODriveUserData* odrv_user_data = static_cast<ODriveUserData*>(user_data);
  odrv_user_data->last_bus_voltage_current = msg;
  odrv_user_data->last_bus_voltage_current_ms = millis();
  odrv_user_data->received_bus_voltage_current = true;
}

bool enableClosedLoopControl() {
  uint32_t lastStateRequestMs[3] = {};
  bool stateRequestSent[3] = {};
  uint32_t startMs = millis();

  for (size_t i = 0; i < 3; ++i) {
    if (odrive_user_data[i]->last_heartbeat.Axis_Error != 0) {
      Serial.print(odrive_names[i]);
      Serial.print(" reported axis error before enabling: 0x");
      Serial.println(odrive_user_data[i]->last_heartbeat.Axis_Error, HEX);
    }
    odrives[i]->clearErrors();
  }

  while (true) {
    bool allDrivesClosedLoop = true;
    uint32_t now = millis();

    for (size_t i = 0; i < 3; ++i) {
      if (odrive_user_data[i]->last_heartbeat.Axis_State !=
          ODriveAxisState::AXIS_STATE_CLOSED_LOOP_CONTROL) {
        allDrivesClosedLoop = false;
        if (!stateRequestSent[i] ||
            (uint32_t)(now - lastStateRequestMs[i]) >= 150) {
          odrives[i]->setState(ODriveAxisState::AXIS_STATE_CLOSED_LOOP_CONTROL);
          lastStateRequestMs[i] = now;
          stateRequestSent[i] = true;
        }
      }

      odrives[i]->setTorque(0.0f);
    }

    if (allDrivesClosedLoop) {
      return true;
    }

    if ((uint32_t)(now - startMs) >= 5000) {
      for (size_t i = 0; i < 3; ++i) {
        if (odrive_user_data[i]->last_heartbeat.Axis_State !=
            ODriveAxisState::AXIS_STATE_CLOSED_LOOP_CONTROL) {
          Serial.print("Failed to enable ");
          Serial.print(odrive_names[i]);
          Serial.print(": state=");
          Serial.print(odrive_user_data[i]->last_heartbeat.Axis_State);
          Serial.print(", axis_error=0x");
          Serial.print(odrive_user_data[i]->last_heartbeat.Axis_Error, HEX);
          Serial.print(", procedure_result=");
          Serial.println(odrive_user_data[i]->last_heartbeat.Procedure_Result);
        }
      }
      return false;
    }

    pumpEvents(can_intf);
    delay(10);
  }
}

// Called for every message that arrives on the CAN bus
void onCanMessage(const CanMsg& msg) {
  for (auto odrive: odrives) {
    onReceive(msg, *odrive);
  }
}
/*
#############
### SETUP ###
#############
*/
void setup() {
  pinMode(LOW_VOLTAGE_WARNING_PIN, OUTPUT);
  digitalWrite(LOW_VOLTAGE_WARNING_PIN, LOW);

  Serial.begin(115200);
  Serial1.begin(115200); //TTL to RS232 converter for MTI-3 IMU

  // Wait for up to 3 seconds for the serial port to be opened on the PC side.
  // If no PC connects, continue anyway.
  for (int i = 0; i < 30 && !Serial; ++i) {
    delay(100);
  }
  delay(200);


  Serial.println("Starting ODriveCAN demo");
  telemetry.printCatalog(Serial, true);

  // Register callbacks for the heartbeat and encoder feedback messages
  odrv0.onFeedback(onFeedback, &odrv0_user_data);
  odrv0.onStatus(onHeartbeat, &odrv0_user_data);
  odrv1.onFeedback(onFeedback, &odrv1_user_data);
  odrv1.onStatus(onHeartbeat, &odrv1_user_data);
  odrv2.onFeedback(onFeedback, &odrv2_user_data);
  odrv2.onStatus(onHeartbeat, &odrv2_user_data);
  odrv0.onBusVI(onBusVoltageCurrent, &odrv0_user_data);

  // Configure and initialize the CAN bus interface. This function depends on
  // your hardware and the CAN stack that you're using.
  if (!setupCan()) {
    Serial.println("CAN failed to initialize: reset required");
    while (true); // spin indefinitely
  }

  Serial.println("Waiting for ODrives...");
  while (!odrv0_user_data.received_heartbeat ||
         !odrv1_user_data.received_heartbeat ||
         !odrv2_user_data.received_heartbeat) {
    pumpEvents(can_intf);
  }

  Serial.println("found ODrives");

  // Passthrough (no ramp): the model assumes the commanded torque is
  // applied instantly, and a ramp adds unmodelled lag. For ramped torque use
  // INPUT_MODE_TORQUE_RAMP + controller.config.torque_ramp_rate on the ODrive.
  Serial.println("Setting torque control mode (passthrough)...");
  for (ODriveCAN* odrive : odrives) {
    odrive->setControllerMode(ODriveControlMode::CONTROL_MODE_TORQUE_CONTROL, ODriveInputMode::INPUT_MODE_PASSTHROUGH);
  }

  Serial.println("Enabling closed loop control...");
  if (!enableClosedLoopControl()) {
    Serial.println("Startup halted; holding zero torque while CAN remains serviced.");
    while (true) {
      for (ODriveCAN* odrive : odrives) {
        odrive->setTorque(0.0f);
      }
      pumpEvents(can_intf);
      delay(10);
    }
  }

  Serial.println("ODrives running!");
}

/*
############
### LOOP ###
############
*/

void loop() {
  pumpEvents(can_intf); // This is required on some platforms to handle incoming feedback CAN messages
                        // Note that on MCP2515-based platforms, this will delay for a fixed 10ms.
                        //
                        // This has been found to reduce the number of dropped messages, however it can be removed
                        // for applications requiring loop times over 100Hz.

  uint32_t currentMillis = millis();

  static uint32_t lastBusVoltageRequestMs = 0;
  static bool busVoltageRequestFailureReported = false;
  if ((uint32_t)(currentMillis - lastBusVoltageRequestMs) >= 100) {
    lastBusVoltageRequestMs = currentMillis;
    if (!requestBusVoltage()) {
      if (!busVoltageRequestFailureReported) {
        Serial.println("Failed to send ODrive bus voltage request");
        busVoltageRequestFailureReported = true;
      }
    } else {
      busVoltageRequestFailureReported = false;
    }
  }

  static bool lowBusVoltageReported = false;
  static bool staleBusVoltageReported = false;
  const bool busVoltageIsFresh =
      odrv0_user_data.received_bus_voltage_current &&
      (uint32_t)(currentMillis - odrv0_user_data.last_bus_voltage_current_ms) <= 500;
  if (busVoltageIsFresh) {
    staleBusVoltageReported = false;
    const float busVoltage = odrv0_user_data.last_bus_voltage_current.Bus_Voltage;
    if (busVoltage < 22.5f && !lowBusVoltageReported) {
      Serial.print("WARNING: ODrive bus voltage below 22.5 V: ");
      Serial.print(busVoltage, 2);
      Serial.println(" V");
      lowBusVoltageReported = true;
      digitalWrite(LOW_VOLTAGE_WARNING_PIN, HIGH);
    }
  } else if (odrv0_user_data.received_bus_voltage_current && !staleBusVoltageReported) {
    Serial.println("WARNING: ODrive bus voltage reading is stale");
    staleBusVoltageReported = true;
  }

  //MTI PART
  //Read IMU
  while( Serial1.available() > 0 )  
  {  
      xsens_mti_parse( &imu_interface, Serial1.read() );
  }

  updateFlightState(millis());

  // Telemetry on/off commands from the dashboard / serial monitor (non-blocking)
  telemetry.poll(Serial);

  // 100 Hz torque commands. The first command of a profile is sent right
  // away instead of waiting for the next period.
  static uint32_t lastTorqueCommandUs = 0;
  const uint32_t nowUs = micros();
  if (forceTorqueCommand ||
      (uint32_t)(nowUs - lastTorqueCommandUs) >= FF_COMMAND_PERIOD_US) {
    lastTorqueCommandUs = nowUs;
    forceTorqueCommand = false;

    if (feedforwardActive) {
      runFeedforward();
    } else {
      commandZeroTorque();
    }
  }

  // Telemetry: rate limited (default 50 Hz). Printing every channel at a high
  // rate costs loop time and the CAN line gets unhappy, so keep unneeded
  // channels off. Switch them from the dashboard instead of commenting out.
  if (telemetry.due(millis())) {
    const uint32_t nowPrint = millis();

    // -1 age means that IMU output has never been received.
    if (telemetry.on(TLM_IMU_AGE)) {
      Telemetry::value(Serial, "QuatAgeMs", receivedQuaternion ? (long)(nowPrint - lastQuaternionMs) : -1L);
      Telemetry::value(Serial, "GyroAgeMs", receivedGyro ? (long)(nowPrint - lastGyroMs) : -1L);
    }
    if (telemetry.on(TLM_FF_TORQUE)) {
      // Commanded model-frame torque (after clamping) and profile time
      // since freefall was confirmed. FF-t holds its last value after
      // control stops, so it gives the length of the run.
      Telemetry::value(Serial, "FF-tau-x", ff_torque[TAU_X]);
      Telemetry::value(Serial, "FF-tau-y", ff_torque[TAU_Y]);
      Telemetry::value(Serial, "FF-tau-z", ff_torque[TAU_Z]);
      Telemetry::value(Serial, "FF-t", feedforwardTimeS, 3);
      Telemetry::value(Serial, "FF-active", feedforwardActive ? 1L : 0L);
    }
    if (telemetry.on(TLM_FLIGHT)) {
      Telemetry::value(Serial, "AccelerationMagnitude", accelerationMagnitude, 2);
      Telemetry::value(Serial, "Airborne", flightState == FlightState::FREEFALL ? 1L : 0L);
    }
    if (telemetry.on(TLM_EULER)) {
      Telemetry::value(Serial, "Roll", euler_pry[0], 2);
      Telemetry::value(Serial, "Pitch", euler_pry[1], 2);
      Telemetry::value(Serial, "Yaw", euler_pry[2], 2);
    }
    if (telemetry.on(TLM_QUAT)) {  // attitude, scalar-first, sensor -> local (ENU) frame
      Telemetry::value(Serial, "q-w", quaternion_wxyz[0], 5);
      Telemetry::value(Serial, "q-x", quaternion_wxyz[1], 5);
      Telemetry::value(Serial, "q-y", quaternion_wxyz[2], 5);
      Telemetry::value(Serial, "q-z", quaternion_wxyz[3], 5);
    }
    if (telemetry.on(TLM_ACCEL)) {
      Telemetry::value(Serial, "AccelX", acceleration[0], 2);
      Telemetry::value(Serial, "AccelY", acceleration[1], 2);
      Telemetry::value(Serial, "AccelZ", acceleration[2], 2);
    }
    if (telemetry.on(TLM_GYRO)) {  // body angular rates [rad/s], straight from the IMU
      Telemetry::value(Serial, "GyroX", gyro_rad_s[0]);
      Telemetry::value(Serial, "GyroY", gyro_rad_s[1]);
      Telemetry::value(Serial, "GyroZ", gyro_rad_s[2]);
    }
    if (telemetry.on(TLM_BUS_VOLTAGE) && busVoltageIsFresh) {
      Telemetry::value(Serial, "BusVoltage", odrv0_user_data.last_bus_voltage_current.Bus_Voltage, 2);
    }
    if (telemetry.on(TLM_WHEELS)) {
      static const char* const posNames[] = {"odrv0-pos", "odrv1-pos", "odrv2-pos"};
      static const char* const velNames[] = {"odrv0-vel", "odrv1-vel", "odrv2-vel"};
      for (size_t i = 0; i < 3; ++i) {
        if (!odrive_user_data[i]->received_feedback) continue;
        Telemetry::value(Serial, posNames[i], odrive_user_data[i]->last_feedback.Pos_Estimate);
        Telemetry::value(Serial, velNames[i], odrive_user_data[i]->last_feedback.Vel_Estimate);
      }
    }
  }
}

// Called when the library decoded an inbound packet
void imu_callback( XsensEventFlag_t event, XsensEventData_t *mtdata )
{
    switch( event )
    {
        case XSENS_EVT_QUATERNION:
            if( mtdata->type == XSENS_EVT_TYPE_FLOAT4 )
            {
                // Keep the raw quaternion (scalar-first w, x, y, z) for telemetry
                quaternion_wxyz[0] = mtdata->data.f4x4[0];
                quaternion_wxyz[1] = mtdata->data.f4x4[1];
                quaternion_wxyz[2] = mtdata->data.f4x4[2];
                quaternion_wxyz[3] = mtdata->data.f4x4[3];
                lastQuaternionMs = millis();
                receivedQuaternion = true;

                // Convert the quaternion to euler angles (telemetry 'euler' channel only)
                xsens_quaternion_to_euler( mtdata->data.f4x4, euler_pry );

                // Convert from radians to degrees
                euler_pry[0] *= (180.0 / PI);
                euler_pry[1] *= (180.0 / PI);
                euler_pry[2] *= (180.0 / PI);
            }
            break;

        case XSENS_EVT_ACCELERATION:
            if( mtdata->type == XSENS_EVT_TYPE_FLOAT3 )
            {

                acceleration[0] = mtdata->data.f4x3[0];
                acceleration[1] = mtdata->data.f4x3[1];
                acceleration[2] = mtdata->data.f4x3[2];
                lastAccelerationMs = millis();
                lastAccelerationUs = micros();
                ++accelerationSampleCount;
            }
            break;

        case XSENS_EVT_RATE_OF_TURN:
            if( mtdata->type == XSENS_EVT_TYPE_FLOAT3 )
            {
                // Body angular rate in rad/s
                gyro_rad_s[0] = mtdata->data.f4x3[0];
                gyro_rad_s[1] = mtdata->data.f4x3[1];
                gyro_rad_s[2] = mtdata->data.f4x3[2];
                lastGyroMs = millis();
                receivedGyro = true;
            }
            break;

        case XSENS_EVT_PRESSURE:
            if( mtdata->type == XSENS_EVT_TYPE_U32 )
            {
                pressure = mtdata->data.u4;
            }
            break;

        case XSENS_EVT_TEMPERATURE:
            if( mtdata->type == XSENS_EVT_TYPE_FLOAT )
            {
                temperature = mtdata->data.f4;
            }
            break;
            
        // Catches all other unused Xsens events and silences the -Wswitch warnings
        default:
            break; 
    }
}
