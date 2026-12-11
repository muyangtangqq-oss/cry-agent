# Feedback Learning in the Isolated Full-App Copy

This copy wires family-level feedback calibration into the complete Cry-Agent
application without changing the production worktree or service.

## Integrated flow

1. `PilotStore.log_result()` persists the classifier's complete `all_scores`
   probability vector alongside the existing pilot event.
2. `FamilyFeedbackRuntime` mirrors only pseudonymous metadata and
   probabilities into `feedback.db`. Audio paths are not copied.
3. The existing `/api/pilot/feedback` route records the parent's answer and
   synchronizes it to the learning store.
4. `/api/feedback-learning/cycle` runs a chronological per-family shadow test.
5. A candidate replaces the isolated champion artifact only when the
   configured safety gates pass.
6. `/api/feedback-learning/calibrate` applies the active artifact to a stored
   probability vector for a given family.

## Additional endpoints

- `GET /api/feedback-learning/summary`
- `GET /api/feedback-learning/active-learning?limit=20`
- `GET /api/feedback-learning/runs?limit=20`
- `POST /api/feedback-learning/calibrate`
- `POST /api/feedback-learning/cycle`
- `POST /api/feedback-learning/test/seed`

The seed endpoint is available only when
`CRY_AGENT_FEEDBACK_TEST_MODE=1`. It creates synthetic pilot events without
audio.

## Isolated environment

The verification process uses:

- source and model copies under this directory;
- `full_app_runtime/pilot` for pilot data;
- `full_app_runtime/feedback` for calibration data;
- `full_app_runtime/profile.json` for the application profile;
- loopback port `8011`, while production remained on `8000`.

The feedback path has no audio upload or playback endpoint. Audio only enters
the legacy classifier endpoint, which was not called during this verification.

## Safety behavior

`safe-default` requires sufficient pain and non-pain evaluation records and
enforces limits on log loss, accuracy, ECE, false-pain rate, and pain recall.
The synthetic test data intentionally has no pain labels, so the safe profile
must reject promotion.

`synthetic-smoke` lowers only the sample-count requirements for local
integration testing. It must not be used to justify a production rollout.
