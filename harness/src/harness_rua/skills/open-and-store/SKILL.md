---
name: open-and-store
description: Coordinate opening, temporary clearance and final storage.
metadata:
  version: "0.1.0"
  capabilities: [observation]
  cues: [open, 打开]
  children: [articulated-interaction, obstacle-relocation, constrained-placement]
---
For opening followed by storage, preserve explicit order and protected goals.
Use articulated-interaction to predict swept space and subsequent pickup
clearance. With evidence of obstruction compare an alternate approach against
obstacle-relocation to an accessible support outside the sweep. Do not stage
by default. Check each release and refresh the scene between steps. Consult
constrained-placement for entry, finger opening and withdrawal. Verify all
lasting goals together after the last release.
