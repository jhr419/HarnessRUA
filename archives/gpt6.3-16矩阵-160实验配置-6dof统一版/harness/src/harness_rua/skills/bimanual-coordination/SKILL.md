---
name: bimanual-coordination
description: Coordinate two arms using head and wrist views, measured grip and clearance.
metadata:
  version: "0.1.1"
  capabilities: [observation, bimanual]
  children: [plan-from-release, articulated-interaction, constrained-placement, obstacle-relocation, open-and-store, push-access]
---
Cross-check apparent depth and occlusion across head and both wrist views. Use the nearer arm when it has a clear approach. Reserve space for the other wrist, held payload and exit. Keep the idle arm clear of the active arm's sweep.
On a thin item, aim near the lowest reachable grasp centre and close across a narrow, solid section. If descent stalls with the jaws still open, compare measured height with the target and adjust height or lateral alignment before retrying. A plan with zero executed steps calls for a different reachable approach.
A close command alone cannot establish retention. Compare actual finger travel and force with wrist images during lift. For slots, stacks and holes align both ends and allow room for the fingers to open and withdraw. Check stability after release.
