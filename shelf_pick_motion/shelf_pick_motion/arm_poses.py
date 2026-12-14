"""Named arm poses (joint angles in radians).

HOME        = the start pose of the simulation (arm straight up)
READY_SHELF = arm in front of the shelf, gripper pointing into it
READY_TRAY  = arm turned towards the tray, also used to keep the arm out of
              the camera view while the camera looks at the shelf
READY_SHELF and READY_TRAY were found with tools/offline_reach_check.py and
checked to be collision free. They are also used as starting guesses for IK.
"""

JOINTS = ['shoulder_pan_joint', 'shoulder_lift_joint', 'elbow_joint',
          'wrist_1_joint', 'wrist_2_joint', 'wrist_3_joint']


def _named(values):
    return dict(zip(JOINTS, values))


HOME = _named([0.0, -1.57, 0.0, -1.57, 0.0, 0.0])
READY_SHELF = _named([-0.291, -1.844, 1.690, -0.676, -2.066, -1.079])
READY_TRAY = _named([0.817, -1.549, 1.305, -0.511, -2.327, -1.561])
