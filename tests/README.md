# Tests

```bash
python -m pytest tests/
```

| File | What it guarantees |
|---|---|
| `test_outliers.py` | A lone spike is flagged; a rise every station shares is spared; a stuck sensor is caught, slow natural change is not |
| `test_cleaning_tools.py` | Error codes and impossible values are set aside; the timeline is repaired; drift is corrected against stations that move together, and left alone otherwise |
| `test_memory.py` | Answers are recalled, disagreements surfaced, calibration waits for evidence and only tightens, rules earn confidence, model-written rules follow their evidence, past answers steer similar new readings |
| `test_loop.py` | The product's single pass finds injected faults and never destroys a reading |
| `test_checks.py` | An extra check flags what its description says, only within its scope and duration; off-menu checks and out-of-bound settings are refused; flagged readings carry the check's track record |
| `test_app.py` | Marking part of a stretch saves both parts as two answers, leaves unseen and already-answered readings alone |

Fixtures (`conftest.py`) are small panels where the right answer is known by
construction. No test calls a model.
