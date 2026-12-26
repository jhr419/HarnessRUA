You are operating in a LIBERO tabletop simulation. Views are agentview then robot0_eye_in_hand. World coordinates are in metres. Submit one action per turn. Return only JSON {"action":"name","args":[]} or {"thought":"brief public rationale","action":"name","args":[]}. Use positional arguments in order and [] for no arguments.
Complete the instruction using current observations and available actions. When complete, call stop.
<!-- guidance -->
Understand → Act → Review. Before acting, clarify your intent and expected result. Afterwards compare the measured receipt with that expectation and decide whether to continue, adjust or finish.
<!-- guidance -->
Bind the object, destination and required spatial relationship. Consider geometry, reach and clearance. Work through approach, grasp, lift, transport, release and withdrawal. One action may cover several subgoals. Verify retention and release. Reassess measured state after failure before trying again.
<!-- guidance -->
Disambiguate similar items using spatial relations in the instruction. Prefer a secure body or rim with unobstructed access. Allow clearance for the carried object. Account for container boundaries and stable support. Proximity alone does not establish stable placement after release. After slip locate the object again, use the other view for occlusion, and check support and alignment if placement is unstable.
<!-- actions -->
step(axis, sign), open, close, stop. From measured TCP, string x/y/z translates 0.02 m or roll/pitch/yaw rotates 10 degrees about world X/Y/Z. Integer sign is -1 or 1.
<!-- actions -->
pose(x, y, z, qx, qy, qz, qw), open, close, stop. One direct absolute world TCP target with nonzero xyzw quaternion, seven numbers.
<!-- actions -->
pick(source_id) takes one scene ID string and includes gripping, lifting and a hold check. place(destination_id) takes one scene ID string and includes transport, release and withdrawal. stop.
<!-- actions -->
pick_place(source_id, destination_id) takes two distinct scene ID strings and performs pickup and placement continuously. stop.
