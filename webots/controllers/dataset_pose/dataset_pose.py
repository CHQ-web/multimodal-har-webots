"""Apply a seated pose to the articulated Webots Pedestrian model."""

import math
from controller import Supervisor

robot = Supervisor()
node = robot.getSelf()
angles = {
    "leftLegAngle": -math.pi / 2,
    "rightLegAngle": -math.pi / 2,
    "leftLowerLegAngle": math.pi / 2,
    "rightLowerLegAngle": math.pi / 2,
    "leftFootAngle": 0.0,
    "rightFootAngle": 0.0,
    "leftArmAngle": -0.18,
    "rightArmAngle": -0.18,
    "leftLowerArmAngle": -0.42,
    "rightLowerArmAngle": -0.42,
    "leftHandAngle": 0.0,
    "rightHandAngle": 0.0,
    "headAngle": 0.0,
}
for name, value in angles.items():
    node.getField(name).setSFFloat(value)

while robot.step(int(robot.getBasicTimeStep())) != -1:
    pass
