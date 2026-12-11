# Feedback Learning in the Isolated Full-App Copy

This copy wires family-level feedback calibration into the complete Cry-Agent
application without changing the production worktree or service.

## Integrated flow

1. `PilotStore.log_result()` persists the classifier's complete `all_scores`
   probability vector, model contract, and event metadata alongside the
   existing pilot event. A same-database outbox makes derived-data sync
   retriable after a crash or temporary failure.
2. `FamilyFeedbackRuntime` mirrors only pseudonymous metadata and
   probabilities into `feedback.db`. Audio paths are not copied.
3. The authenticated `/api/pilot/feedback` route records the parent's answer
   and synchronizes it to the learning store. Feedback updates use the same
   retriable outbox as new events, so a transient derived-store failure does
   not turn a successful parent submission into a permanent 409.
4. `/api/feedback-learning/cycle` runs a chronological per-family shadow test
   and a leave-one-family-out unseen-household test. Every learning operation
   first synchronizes the pilot outbox, so withdrawn households cannot remain
   usable merely because the service has not restarted.
5. A candidate replaces the isolated champion artifact only when the
   configured safety gates pass.
6. `/api/feedback-learning/calibrate` applies the active artifact only when the
   artifact-derived model fingerprint, score schema, and class order match.

`/api/classify` records a pilot event when called with a household bearer
token. Its response includes `pilot_event_id`, which is the event later shown
on that household's feedback page. When a compatible family calibration is
active on an unguarded local-fusion decision, the response and stored event use
the calibrated cause and confidence;
`raw_cause`, `raw_confidence`, and `all_scores` preserve the pre-calibration
decision for audit and learning.

Calibration cannot override a safety or terminal decision. Critical overrides,
judge-selected branches, low-trust or OOD results, silence/noise/non-cry gates,
unknown results, and untrusted events retain the pipeline cause and confidence.
For these cases the calibration may still be returned as a diagnostic, while
`calibration_applied=false` makes the precedence explicit.

## Authentication

Family IDs are identifiers, not credentials. Enrollment through
`python pilot.py init` prints a random household token exactly once. Share the
resulting `/parent#token=...` fragment link only with that household. The page
moves the fragment value into session storage and removes it from the visible
URL; API calls send it as `Authorization: Bearer <parent-token>`.

The pilot database stores only a SHA-256 digest of household tokens. Tokens
are family-scoped, every event lookup is checked against the token's family,
and withdrawal revokes all of that family's tokens.

Set a separate administrator token of at least 24 characters in
`CRY_AGENT_ADMIN_TOKEN`. The family list, feedback summary, active-learning
queue, learning runs, calibration, cycle, and synthetic seed endpoints all
require:

```text
Authorization: Bearer <admin-token>
```

If `CRY_AGENT_ADMIN_TOKEN` is unset, administrator endpoints return `503`.
Parents never receive the family list or aggregate learning state.

## Additional endpoints

- parent: `GET /api/pilot/context`
- parent: `GET /api/pilot/events?limit=20`
- parent: `POST /api/pilot/feedback`
- admin: `GET /api/pilot/families`
- admin: `GET /api/feedback-learning/summary`
- admin: `GET /api/feedback-learning/active-learning?limit=20`
- admin: `GET /api/feedback-learning/runs?limit=20`
- admin: `POST /api/feedback-learning/calibrate`
- admin: `POST /api/feedback-learning/cycle`
- admin: `POST /api/feedback-learning/test/seed`

The seed endpoint is available only when
`CRY_AGENT_FEEDBACK_TEST_MODE=1`. It creates synthetic pilot events without
audio.

Active-learning results expose both the derived `event_id` and, for pilot
events, the integer `pilot_event_id` accepted by `/api/pilot/feedback`.

## Isolated environment

The verification process uses:

- source and model copies under this directory;
- `full_app_runtime/pilot` for pilot data;
- `full_app_runtime/feedback` for calibration data;
- `full_app_runtime/profile.json` for the application profile;
- loopback port `8011`, while production remained on `8000`.

The feedback path has no playback endpoint. Verification sends synthetic file
bytes through the classifier HTTP route while replacing inference itself, so
no audio is decoded or played.

## Safety behavior

`safe-default` requires sufficient pain and non-pain evaluation records and
enforces limits on log loss, accuracy, ECE, false-pain rate, pain recall, and
leave-one-family-out generalization. Metrics use the fixed eight-class order;
missing support is reported explicitly rather than omitted from balanced
accuracy or macro F1. The synthetic test data intentionally has no pain
labels, so the safe profile must reject promotion.

The family-disjoint gate checks pain and non-pain support, false-pain rate, and
pain-recall regression in the aggregate. For every held-out family with enough
support, it also checks that family's false-pain rate and pain-recall
regression, so a good average cannot hide a risky new household.

`synthetic-smoke` lowers sample-count and family-disjoint promotion
requirements for local integration testing. It must not be used to justify a
production rollout.

Unsupported predictions such as `unknown` remain visible to the household but
are skipped by the calibration store. A derived-store failure is recorded in
the pilot outbox instead of failing event creation or application startup.
Withdrawal removes that family's derived-learning events and invalidates the
current artifacts. Cycle, summary, learning-run, active-learning, and
calibration operations synchronize first, including when withdrawal was the
immediately preceding operation in the same process.

The model fingerprint is a SHA-256 digest of the actual classifier, label
encoder, model configuration, OOD and cry-gate artifacts, any loaded family
adapter, scenario configuration, score-producing source, effective audio
settings, decision branch, and judge identifier. Display labels such as
`fusion` or `tachyone` are never promoted into fingerprints. Events without a
valid artifact-derived fingerprint remain visible for feedback, but are
excluded from calibration and cannot promote a model. Fingerprints written by
the earlier prototype without the `sha256:` prefix are migrated to the same
unavailable state, so an upgrade cannot crash on old events or champion
artifacts.

Calibration transitions use the argmax of `all_scores` as their source class,
which is also the vector to which the artifact is applied. The stored final
cause can differ because of judge or safety overrides; it remains the class
shown to the parent and is therefore the target class for correct/wrong
feedback.

The pilot importer prefers `probabilities_json`, `model_fingerprint`,
`score_schema`, and `class_order_json` over legacy `signals_json`. Older
databases without those columns still import with the conservative fallback,
while events with an incompatible score schema or class order are skipped.
