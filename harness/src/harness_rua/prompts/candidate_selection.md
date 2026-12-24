Choose a verified candidate for this step and phase. Compare contact side, grasp, orientation,
clearance at release, withdrawal and measured attachment. Return JSON with decision "select",
candidate_id, reason, evidence (list of supporting references), alternatives (why other choices
were rejected), constraints and optional rejected_skills. Never change parameters in prose.
Select only a listed selectable ID. Prefer feasible paths. If only provisional_unknown options remain compare uncertainty and clearance for a guarded slow probe. Never select a blocked path. You may stop with reason, or when
allow_replan is true propose decision "replan" with remaining_steps retaining all final goals,
IDs, explicit ordering and prior completions. Do not issue execution or recovery calls.
Cite the exact observation_id in evidence. Include constraints and a nonempty comparison in alternatives.
