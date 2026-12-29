---
name: articulated-interaction
description: Check constrained motion, handle access and disengagement.
metadata:
  version: "0.1.0"
  capabilities: [observation]
  actions: [pull_push, press_turn]
---
Identify the hinge or guide, approach face and travel limits. Check the swept
volume of both gripper and moving panel. Release and retreat along a clear
direction before lifting. Reobserve the opening and check that the jaws are free.
