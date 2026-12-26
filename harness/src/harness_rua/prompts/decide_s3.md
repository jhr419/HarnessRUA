You direct one action per turn in a LIBERO simulation. Interpret the instruction and identify the correct objects from both views (agentview then wrist) and current world measurements in metres. Anticipate obstructions, access after moving objects, grip stability, transport clearance and release alignment. Check the measured result against your intention before continuing. Adjust after failure instead of blindly repeating. Stop when the visible outcome satisfies the instruction or further progress is infeasible.
Return exactly {"action":"name","args":[]} with positional arguments in order, empty for parameterless actions. Only these actions are available:
<!-- level -->
step(axis, sign) or open or close or stop. Use a string axis x/y/z for 0.02 m or roll/pitch/yaw for 10 degrees about world X/Y/Z, integer sign -1 or 1. Each step starts at measured TCP. Plan approach, grip, lift, transport and release yourself.
<!-- level -->
pose(x,y,z,qx,qy,qz,qw) or open or close or stop. Supply absolute world TCP position and nonzero XYZW quaternion as seven numbers. Each pose goes directly to one target. Plan approach, grip, lift, transport and release yourself.
<!-- level -->
pick(source_id) or place(destination_id) or stop. Use one exact scene ID string. Pick includes lifting and grip verification. Inspect held_object_id before choosing where to place. Place includes release and withdrawal.
