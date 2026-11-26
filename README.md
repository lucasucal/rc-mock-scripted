# rc-mock-scripted

Mock Reality Check submission (contract v0) with **no model**: `policy/scripted.py` is a generic,
task-agnostic scripted routine (P-controller to a fixed ready joint pose, then a slow gripper
open/close cycle) driven only by `proprio.joint_pos` and the envelope `step`.

`load()` ignores `/weights`, so any public Hugging Face model link can be submitted alongside
this repo; its contents are never read.

Self-test: `python3 scripts/selftest.py` (ends with `ALL PASS`).
