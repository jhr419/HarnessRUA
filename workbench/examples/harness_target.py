"""Integration sketch: caller supplies construction and packet-conversion callbacks."""
from harness_rua_workbench.step_gate import GateClosed
from harness_rua_workbench.target_base import BaseDebugTarget


class HarnessTarget(BaseDebugTarget):
    def __init__(self, build_engine, manifest, snapshot, camera, manual):
        self.build_engine = build_engine
        self.manifest, self.snapshot = manifest, snapshot
        self.camera, self.manual = camera, manual
        self.engine = None
    def get_manifest(self):
        return self.manifest(self.engine)
    def get_snapshot(self):
        return self.snapshot(self.engine)
    def get_camera_frame(self, camera_id):
        return self.camera(self.engine, camera_id)
    def invoke_tool(self, name, arguments, *, bypass_state_guard=False):
        return self.manual(self.engine, name, arguments, bypass_state_guard)
    def run(self, gate, stop_event):
        engine, close = self.build_engine()
        self.engine = engine
        append, call = engine.logger.append, engine.dispatcher.call
        def check(kind, **context):
            if stop_event.is_set():
                raise GateClosed()
            gate.checkpoint(kind, **context)
        def log(event):
            if event.type == 'StateEnterEvent':
                check('StateEnter', state_id=event.state_id)
            return append(event)
        def invoke(name, arguments, **options):
            check('PreToolUse', state_id=engine.state_id, tool_name=name)
            result = call(name, arguments, **options)
            check('PostToolUse', state_id=engine.state_id, tool_name=name)
            return result
        engine.logger.append, engine.dispatcher.call = log, invoke
        try:
            engine.run()
        finally:
            engine.logger.append, engine.dispatcher.call = append, call
            close()
