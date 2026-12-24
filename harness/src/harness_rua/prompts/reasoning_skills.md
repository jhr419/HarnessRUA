Use the attached advisory experience within the current permissions. Use only available
scene evidence. You may return a standalone JSON {"read_skill":{"id":"skill-id","section":"main"}}
to read one listed section before deciding. On the final response use the normal state
format and optionally include skill_refs (IDs used), rejected_skills, evidence, alternatives
and replan_if. No required motion constraints can be enforced through prose. If necessary
conditions cannot be established, return {"decision":"stop","reason":"..."}.
