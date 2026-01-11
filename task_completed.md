# Task Checklist

- [ ] Analyze `simple_api.py` current state and user's recent changes. <!-- id: 0 -->
- [ ] Create `implementation_plan.md` to outline the logic changes for default reference audio fallback. <!-- id: 1 -->
- [ ] Implement the fallback logic in `simple_api.py`:
    - Update `MODELS` dict to include defaults (and fix the `sovits` path mismatch).
    - Update `generate_speech` function to use `inp.param` or `model_conf.get("default_param")`. <!-- id: 2 -->
- [ ] Verify the implementation with `test_api.py` (omit ref args in test to trigger defaults). <!-- id: 3 -->
