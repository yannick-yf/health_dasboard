# Recent Session Log (append-only narrative)

Chronological, oldest first. Add new dated entries at the bottom when something durable happens.
This is the "what actually happened recently" complement to the stable topic files (`00`-`06`) —
read it for continuity on decisions and tone, not as the source of current truth (that's
`00_START_HERE.md` plus the live CSVs).

## Sep 11 2026
Answered a direct factual question ("what was my last RDL best performance") from the training log:
most recent RDL was submaximal (70×8 @ RIR2-3), his real recent best was 71.5×8 (RIR1) three weeks
earlier — flagged as under-loading, recommended returning to 72.5kg.

## Sep 13 2026 — cut wind-down begins
Full weekly review: waist at an all-time low (80.0, tying a prior low), weight 7dMA barely moving
(−0.21kg/wk), strength holding — textbook recomp. But waist's rate of improvement had clearly
slowed (7dMA moved only 0.15cm over the fortnight) → **decision: start ramping the deficit down,
300→200**, framed explicitly as "the cut stopped paying, time to start feeding the muscle side"
rather than "stopping." Separately established (via a strength-vs-bodyweight analysis) that his
lifts sit at ~1.1-1.3× bodyweight — a real but not large intermediate level — meaning the
bottleneck to "looking like a lifter" is muscle, not remaining fat; cutting further would mostly
make him look skinnier, not more muscular. Also researched training-frequency evidence (Pelland
2024 meta-analysis: frequency doesn't matter when volume is equated) and, combined with a
basketball game eating into what should've been a rest day, agreed to trial a 4-day week for one
cycle (cycle 9) rather than the normal 5-day, purely as an in-cut recovery accommodation — not a
program change.

## Sep 14-17 2026 — cycle 9 (4-day trial), first ramp week
Deficit 200 confirmed active. Upper C session: incline DB press broke a month-long 24kg stall
(→26kg), wide-grip pulldown hit a rep-PR — initially mis-attributed to the (not-yet-started)
deficit change, self-corrected once the actual date math was checked (the PR session came off a
well-fed rest day, unrelated to the ramp). A Lower B/hack-squat session got mislabeled "Lower A" at
one point and was corrected from the actual exercise list in the log. Researched hack-squat machine
physics (empty sled weight + ~45° incline discount effective load) in response to a question about
what the number "means" — concluded machine numbers aren't standardizable across gyms/people, back
squat (~1.1× bodyweight) is the real strength gauge. A Thai-food dinner became a useful natural
experiment: comparing a heavy-soy-sauce version (Aug 27, big waist spike) against a light-soy-sauce
version of the same dish (Sep 17, tiny spike) established that **restaurant-meal waist water is
sodium/soy-dose-dependent**, distinct from the separate onion/garlic FODMAP-gas mechanism.

## Sep 18-19 2026
A 4-night cluster of ~4am wakes began (nightmare+pee / nightmare / pee / dry-thirst-wake), no
single consistent dietary trigger identified; broke on its own Sep 19. Weekly review (Sep 13-19):
ramp landing ~175-190 real deficit, both weight and waist still trending down, cluster broken.
Cycle 9 closed at 4/5 sessions (Lower A intentionally skipped per the recovery-trial design);
**cycle 10 opened Sep 19 with Upper A**, and the close-grip row hit its 52kg target with a clean PR
— confirming the earlier "under-loading" read (it wasn't a real plateau, he'd simply stopped
pushing the weight).

## Sep 20-23 2026
Sunday weekly review: squat hit 82.5×5 (new PR) and RDL hit 75×8 at RIR2 (a big jump past the
72.5kg target, since he clearly had more in the tank) — both while still in a deficit, a good sign
for the ramp. Deficit held at 200 (waist not stalled). Researched and discussed periodization —
concluded not needed yet, plain double-progression still working on most lifts. Waist crossed
**sub-80 for the first time** on Sep 21 (79.8) and confirmed real the next day (79.7) — the leanest
point of the entire cut. Around this point Yannick also reported a new visual observation: 4 abs
visible when contracted but barely when relaxed, alongside a feeling of "looking skinnier" even as
strength kept climbing. This was explained as two compatible-but-distinct things: (1) several
recent PRs were under-load *corrections*, not new hypertrophy; (2) a long deficit depletes muscle
glycogen, which flattens visual fullness reversibly, independent of any real muscle loss (strength
still rising is itself evidence muscle is being protected, not lost). A step to Deficit=100 was
recommended given the goal-2-vs-goal-1 tradeoff becoming visible — **Yannick explicitly declined
it**, preferring to re-decide fresh at the next clean weekly review rather than react immediately,
and reassured by the glycogen/strength explanation. Decision: **hold 200**, revisit "fresh on
Sunday" (Sep 27). A new minor, unconfirmed hypothesis was raised: dinner-time Greek yogurt possibly
contributing to a soft lower-belly look via overnight dairy digestion/bloat (not tested yet).

## Sep 24-26 2026 — south-of-France trip
Yannick got an **Apple Watch Series 12** (new high-frequency HR sensor, Readiness score, Sleep
Score). Researched the new hardware/features (post-training-cutoff) and gave watch-face/complication
recommendations tailored to his priorities (kept steps/exercise-shortcut/timer, added the new
Readiness-score and Heart-rate complications, kept Sleep Score given the active nocturia
investigation, merged weather into one slot). Separately declined a request to surface Apple's
"Total calories" (Active+Resting) as a watch complication — explained it isn't exposed as a native
complication anyway, and more importantly it's Apple's *own* TDEE estimate, the same number already
known to under-read his real deficit by ~200/day; using it would risk quietly reintroducing that
bias. A schedule change (rest day, then travel) meant Cycle 10 closed incomplete at 4/5 sessions
(missing its Lower B); **cycle 11 started Fri Sep 25 with Upper B instead of the usual Upper A**,
re-sequenced around the trip (checked and confirmed the muscle-group recovery spacing was actually
fine despite the unusual order). Weight tracking paused for the trip (no scale); waist-only
tracking Fri→Mon. Sessions during the trip: Upper B (Sep 25, Basic Fit, small PRs on OHP and
triceps pushdown) and Lower B (Sep 26, Basic Fit Martigues — hack squat felt heavier there, a known
Martigues venue-feel effect, not a real regression; jackknife progressed to 40kg). Sleep stayed
clean through the trip so far, no travel disruption. **iCloud sync repeatedly lagged during the
trip** (phone→iCloud upload delay) — worked around by having Yannick paste the exported JSON
directly into the conversation when needed, which was written straight to the iCloud path and
merged normally.

## Sep 27 2026 (status: unclear as of migration)
The planned "revisit 200-vs-100 fresh on Sunday" review does not appear to have happened in this
session before the migration to Codex began — **first thing a new session should do is check with
Yannick whether that review happened elsewhere, and if not, run it** using the waist trend from
`00_START_HERE.md` plus whatever fresh data exists by then.

## Sep 28 2026 — migration from Claude Code to Codex
Yannick decided to switch tools. This whole `docs/context/` folder plus the repo-root `AGENTS.md`
were created in this session specifically to carry everything forward: the memory files that used
to live automatically in Claude Code's memory system were read in full and reorganized into these
plain files so a new Codex session has full continuity without needing anything outside this repo.
No decisions were changed in the process — this was a context/format migration only.

## Sep 28 2026 — Sunday review deferred
Confirmed that the planned Sep 27 deficit review did not happen. While still in the south of
France, Yannick had no scale readings and skipped waist measurement for two days. He will resume
measurements Sep 29; for the Sep 28 Streamlit update, the last measured weight and waist are being
carried forward as reference values rather than treated as new observations. Review Deficit 200
vs 100 once the update is complete, interpreting the travel-period measurements accordingly.

## Sep 28 2026 — delayed deficit review
Ran the delayed review after the Streamlit update. Sep 21-27 nominal WADP deficit averaged only
~5 kcal/day because Sep 26 included 4,000 kcal consumed (a nominal 940 kcal surplus); excluding
that one-off day, the other six days averaged ~163 kcal/day deficit. Weekly waist average improved
from 80.21 to 79.80 cm and waist 14dMA reached 80.01 cm, but weight from Sep 25 onward and waist for
Sep 27-28 were carried forward during travel. The evidence is therefore insufficient for a clean
200-vs-100 decision. Hold Deficit=200 temporarily and reassess from fresh post-travel measurements
starting Sep 29.

Full weekly comparison (Sep 21-27 vs Sep 14-20): waist average 79.80 vs 80.21 cm and waist 14dMA
80.01 vs 80.26 cm; strength remained green across four sessions. Nominal WADP deficit averaged
5 kcal/day vs 177 prior week, entirely distorted by the one-off Sep 26 travel intake; the other
six days averaged 163 kcal/day. Sleep averaged 7h17 vs 7h21 and steps 8,494 vs 10,008. Weight
averages were not decision-grade because Sep 25-27 were carried forward. Sep 28 then delivered a
clean 8h24 recovery night with no wake or pee after Sep 27's short 5h03 night.

Training retro for Sep 21-27: four sessions and a clearly positive week overall. Sep 23 Upper C
was strongest: incline DB press 26×7 vs 26×6, wide row 52×8 vs 47×11, cable pullover 44×11 vs
40×12, with pulldown held at 66×9 and DB flye successfully moved 18→20kg. Sep 25 Basic Fit Upper B
produced standing OHP 37.5×7 vs 37.5×6, lateral raises 7×15 vs 6×15, overhead triceps 32×12 vs
32×10, preacher curl 18×12 vs 18×11, and pushdown 54×10 vs 50×12; reverse curl was the only small
dip (38×9 vs ×10). Sep 26 Lower B held hack squat at 50×8 despite the known heavier Martigues feel,
while leg curl and extension each added a rep and weighted jackknife moved 38→40kg at essentially
equal e1RM. No systemic regression or recovery warning.

## Sep 28 2026 — ToTheLimitGym and Upper A
Basic Fit Saint-Louis closed, so Yannick moved to ToTheLimitGym, which has nicer but different
equipment. Added it as a distinct location in yf-tracker app v1.6 and bumped the offline cache to
v6; its cable/machine loads must establish new baselines rather than compare with Basic Fit.
Merged Sep 28 Upper A from iCloud (one new session). The export was initially tagged Basic Fit;
after Yannick confirmed the venue, all 19 set rows were corrected to ToTheLimitGym. On
the first review, bench 67.5×4 @0 RIR was too readily compared with the prior Basic Fit 67.5×6 @1.
Yannick correctly noted that all equipment is different, including the bench setup, bar and
plates. Correction: treat the full Sep 28 session as the initial ToTheLimitGym baseline and do not
classify bench as a regression until same-location data exist.

## Sep 29 2026 — new-gym program reassessment begins
Confirmed the Sep 28 Upper A is stored as ToTheLimitGym on all 19 rows, and Yannick confirmed the
deployed v1.6 phone app is current. ToTheLimitGym has substantially better-looking leg equipment,
raising a possible future change from barbell squat toward machine-based quad work. No change was
made yet: use the first Lower B and Lower A visits to establish exact machine variants, setup and
feel, then reassess the two lower sessions while preserving a knee-dominant compound, hip hinge,
unilateral work and knee-flexion/extension coverage.

Yannick plans to take a one-year ToTheLimitGym subscription and gather manufacturer/model
references for the gym's machines over the following days. Once available, use the inventory and
his actual setup/feel notes to evaluate movement overlap and make a targeted program revision.

Web research found ToTheLimitGym's official equipment page: it markets the facility as a Hammer
Strength performance center with 140+ machines, and its leg-area photo confirms several
plate-loaded stations plus selectorized leg equipment. The public page does not list exact models,
so the program redesign still needs Yannick's machine references and hands-on feedback. Sep 29
Lower B was completed, but its new export had not yet reached iCloud even after a sync nudge.

Yannick pasted the Sep 29 equipment-test notes directly. Clear positives were the hack squat, belt
squat, Hammer Strength Iso-Lateral Kneeling Leg Curl, Glute Drive, ab bench and oblique crunch;
leg extension and regular leg curl were also good, while the linear leg press was not liked. The
working direction is a ToTheLimitGym-specific hypertrophy variant that may remove back squats,
while retaining YF-UL5 v1.4 as the Basic Fit/home fallback. No final program revision yet: exact
machine photos/models and upper-body trials are still needed. The pasted sets were not manually
written to training_log.csv because several RIR values were incomplete and the export may arrive.

## Sep 29 2026 — measurements resume
First real post-travel measurement: 72.7 kg and 79.9 cm waist after 71.9/79.7 had been carried
forward. The scale rebound with almost unchanged waist is consistent with restored food,
glycogen and water rather than fat gain. Sleep duration was 6h39; wake/pee quality still pending.
Hold Deficit=200 and wait for several fresh mornings before revisiting 200 vs 100.

Sep 29 sleep detail: no pee, but sleep onset was difficult; 6h39 total. For Budapest Oct 3-5,
Yannick expects up to two poor nights and less controlled food. If both nights are bad, he plans to
book a separate hotel for Sunday-to-Monday. Agreed to treat this as travel noise and not compensate
with extra restriction or forced training.

## Sep 29 2026 — YF-UL5 v1.5 (ToTheLimitGym variants)
From Yannick's equipment test notes plus Hammer Strength model names (Iso-Lateral D.Y. Row,
Chest/Back, Decline Press, Bench Press), built v1.5: three new TTL sessions (Lower A · TTL,
Lower B · TTL, Upper C · TTL), all five v1.4 sessions kept unchanged. Kept exercise names where
the movement is the same (Hack squat, Leg extension, Leg curl allongé, RDL, BSS) so the app's
per-location lookup separates TTL baselines automatically. Glute Drive excluded on purpose
(standing no-direct-glute choice). Program JSON written to iCloud for import; app label bumped to
program v1.5 and sw cache v7 in yf-tracker (uncommitted — Yannick commits/pushes).

Revision same day (Yannick's feedback): Lower A · TTL swaps Bulgarian split squat → Glute Drive
(he didn't recall the no-direct-glute rule and prefers it). Upper C · TTL reworked to machine
equivalents of the same muscles: D.Y. Row takes the lat slot (Upper A keeps the cable pulldowns),
Hammer Strength Iso-Lateral High Row takes the wide-row upper-back/traps slot (to confirm it
exists at TTL).

## Sep 30 2026 — manual Sep 29 equipment-test record
Yannick confirmed there was no phone workout record and authorized reconstructing the Sep 29
equipment test from his notes. A manual minimal yf-tracker JSON was created in iCloud as
`Lower B · TTL`; known hack-squat RIRs were retained and unreported RIRs left blank. Sep 30 sleep
was okay with no pee (duration not yet provided). The JSON merged successfully into
`training_log.csv`: 19 set rows, nine exercises, all tagged ToTheLimitGym.

Sep 30 health update: 72.7 kg again, waist 80.0 cm (from 79.9), and 6h53 sleep. Sep 29 completed
at a nominal 158 kcal WADP deficit. Two stable post-travel mornings remain within the established
waist-low range; hold Deficit=200 and avoid drawing a trend conclusion before more normal data.

## Sep 30 2026 — Upper B optional exercise pattern
Merged a new Upper B at ToTheLimitGym. Yannick wants venue-dependent exercises available as
optional program entries so only performed movements create log rows and each variant keeps its
own performance history. Prepared YF-UL5 v1.6 in iCloud and the app repo: added `Triceps Extension
machine (HS) (optionnel)` at 3×8-12 @1 as an alternative to Overhead triceps, explicitly not extra
volume; bumped the offline cache to v8. Today's machine sets were exported under `Overhead
triceps`, so a CSV relabel is pending Yannick's confirmation.

Same day, added the Flame Sport 3PLX plate-loaded lateral-raise machine as a second optional Upper
B alternative, producing YF-UL5 v1.7 and cache v9. It remains separate from conventional lateral
raises for performance tracking, but is intended to replace those sets at ToTheLimitGym rather
than double side-delt volume. Manufacturer specs confirm independent dual arms and heavy-duty
construction; practical verdict is very good for stability/progression, without claiming a
superior lengthened resistance profile. Import only v1.7 (v1.6 was superseded before import).

Correction: the optional Upper B additions are program-data changes only. Mirroring them into the
PWA's built-in defaults and bumping the service-worker cache was unnecessary, so those uncommitted
app-code edits were reverted. No GitHub Pages deployment is required; importing
`yf-tracker-program-v1.7.json` is the complete update for the current installation.

Yannick imported `yf-tracker-program-v1.7.json` successfully on Sep 30. The program is active on
the phone with the TTL lower/Upper C variants and the optional shoulder press, Flame Sport lateral
raise, and Hammer Strength triceps-extension entries. Nothing remains pending for this update.

Yannick confirmed that Sep 30 used no conventional lateral raises and no overhead-triceps movement:
the three lateral sets were on the Flame Sport 3PLX and the first triceps slot was the Hammer
Strength Triceps Extension. Corrected all six CSV rows to the distinct v1.7 exercise names so
future performance histories do not mix machine and conventional variants.

Rear-delt clarification: Sep 30 also used a dedicated rear-delt machine because ToTheLimitGym has
no obvious convenient cable-fly setup. Corrected those two CSV rows to `Rear delt machine`, but did
not change the app program: cable fly remains preferred and Yannick will look for a workable setup.

Sep 30 Upper B performance review: OHP reached 40×4 @1 for the first time versus 37.5×7 @1 on Sep
25 (Epley 45.3 vs 46.3, ~2% lower—maintenance within normal noise while adapting to a new load and
setup, not a regression). Incline curl 12.5×9 @1 essentially matched 12×11 @1 e1RM while raising
the dumbbell load. Machine work established new TTL baselines: shoulder press 17.5×8 @1, Flame
Sport lateral raise 2.5×9 @1, rear-delt machine 54×9 (RIR unreported), HS triceps extension 51×10
@1, and preacher curl 20×10×3 @1. Pushdown/reverse/hammer curl were not performed. Overall: good
adaptation session, free-weight strength held, no systemic regression.

## Oct 1 2026 — dashboard and data safety maintenance
With Yannick's approval, replaced the retired bulk calculations in Data Entry and Weekly Report
with current WADP arithmetic. The report compares observed nominal deficit, weight 7-day average,
waist 7/14-day averages and distinct sessions from `training_log.csv`; its HTML export matches.
The Deep Dive bulk page now warns that its recommendations are historical. Added up to 10 local
pre-write backups per CSV source for Streamlit saves and tracker merges. Corrected the documented
health header to `user_id`. No personal data was changed, and Git was left for Yannick.
The initial backup helper was placed at the repo root, which broke Streamlit's import of
`data_utils`. Yannick reported it; moved the helper into `frontend/` and updated the merge
script's import path. Verified the default, Data Entry, and Weekly Report pages with Streamlit's
test runner and added an import-path regression check.

## Oct 1 2026 — morning daily review
New health entry: 72.7 kg for the third consecutive fresh post-travel reading; waist 79.8 cm after
79.9 and 80.0 cm. Sep 30 closed at a nominal 173 kcal WADP deficit (Sep 29–30 mean 165.5);
Oct 1 activity and intake are still blank at morning review. Hold the 200 setting; three readings
do not establish a new waist trend, especially before the Budapest weekend. No new phone export
was present yet, so no training merge or performance claim. Sleep duration 7h23 was logged, with
wake/pee status awaiting Yannick's answer.

Yannick added that his sleep challenge over the last couple of nights has been bedtime around
21:30 and waking around 05:00. This is about 7.5 hours in bed; Oct 1 logged sleep is 7h23.
Whether 05:00 is planned or an unwanted early wake, and whether he wakes to pee, is still to be
clarified before interpreting the pattern. Updated the Oct 1 sleep-log note accordingly.

Follow-up: 05:00 is earlier than Yannick wants. He wakes spontaneously and cannot return to sleep.
The trigger is still unclear; pee status at that wake is being checked. Updated the Oct 1 sleep
log and live state. Two nights are insufficient to identify a cause or change the deficit.

## Oct 2 2026 — daily update and TTL sessions
Streamlit was already running on port 8502. Merged the new iCloud export (`YF-UL5 v1.7`): two
sessions, Oct 1 Lower A · TTL and Oct 2 Upper C · TTL; no health rows in the export. Oct 1 health
entry is complete at Move 1,081 and intake 2,813, giving a nominal 268 kcal deficit against the
200 dial; Sep 28–Oct 1 averaged 196 kcal/day. Oct 2 morning entry is 72.2 kg, 79.6 cm waist and
6h36 sleep; Move/intake are pending. Treat the 0.5 kg weight drop and new waist low as single
readings; hold 200 through Budapest travel. Yannick reports Oct 1→2 sleep was okay, with no 05:00
wake or pee, after two earlier nights of waking spontaneously around 05:00 and being unable to
return to sleep. Pee status on those earlier wakes remains unknown.

Training review: Oct 1 Lower A · TTL established new machine baselines. RDL 80×6 @2 gives Epley
96 kg versus the prior 75×8 @2 at 95 kg (~1% higher); build toward 80×8. Belt squat 60 kg fell to
4 reps @0 on set 4 after 8,8, so try ~55 kg for work sets next time. Oct 2 Upper C · TTL is the
first machine baseline for D.Y. Row, High Row, cable pullover and machine lateral raise. Incline
DB press was 25×6×3 @1 with the final rep described as messy; lower the load next time to meet the
8–10 rep target cleanly. Yannick confirmed the final two 40 kg fly sets were machine pec flyes;
with approval, corrected those two CSV rows to `Pec fly machine`, numbered them 1–2, and shifted
later exercise order values. The two 20 kg dumbbell fly sets remain `Écarté haltère pec`.

## Oct 5 2026 — Budapest trip check-in
Yannick confirmed no weight or waist measurements during the Oct 3–5 Budapest trip; health CSV
values 72.2 kg/79.6 cm on those dates are carried forward from Oct 2 and are not observations.
Logged Move/intake imply nominal balances of a 50 kcal deficit Oct 2, an 816 kcal surplus Oct 3,
and a 112 kcal surplus Oct 4 (average nominal surplus ~293 kcal/day). Keep Deficit=200 and do not
compensate; defer weekly comparison to Tue/Wed as requested. Yannick clarified that the calorie
intakes recorded for the trip were rough personal estimates, so these balances are directional,
not precise. The Friday Oct 2 `Upper C · TTL`
record is already in `training_log.csv`; latest iCloud export is from Oct 2 and its dry run showed
all sessions duplicate, so there was no new merge. Oct 5 sleep logged as 7h03, okay, no wake or
pee.

## Oct 6 2026 — daily data update and Upper A review
Streamlit was already listening on port 8502 and returned HTTP 200, so no duplicate instance was
started. Merged the newest iCloud tracker export (`2026-10-05`): one new Upper A session added,
51 duplicate sessions skipped, no health rows. The health CSV currently ends Oct 5; its Budapest
weight/waist values remain carried forward and Move/intake are blank for Oct 5. Asked about Oct
5→6 sleep; response is pending.

Upper A performance at ToTheLimitGym: wide-grip pulldown improved from 70×8×3 on Sep 28 to
70×9,9,8 with full ROM. Close-grip row reached 70×11 @1. Unassisted bench was 65×5×4 (RIR 2→0);
raw Epley e1RM is 75.8kg versus 76.5kg for 67.5×4 on Sep 28, effectively maintained while doing
more work at the unfamiliar setup. Continue leaving about 1 RIR on bench sets. Single-arm pulldown
reached 56×11 @1 versus 56×10 previously. Weighted dips were a little down from Sep 28 (10×7,7,6
vs 10×9,7,7), but one post-travel session is not a systemic regression signal.

Follow-up after Yannick completed the daily health update: Oct 5 logged Move 1,027 and intake
2,841, a nominal WADP deficit of 186 kcal. Oct 6 is the first fresh post-trip measurement at
73.0 kg and 81.0 cm, +0.8 kg/+1.4 cm versus Oct 2. Treat this as a single travel-affected reading;
keep Deficit=200 and wait for normal-condition measurements before judging the direction. Oct 6
sleep logged as 7h55; Yannick described the night as perfect, interpreted as no wake or pee and
recorded in `sleep_log.csv`. Yannick confirmed the daily data update is done and set the weekly
review for Wednesday, Oct 7.

Rechecked the iCloud export at Yannick's request: Oct 5 remains the newest file; all 52 sessions
were already in `training_log.csv`, so no further rows were added. Yannick noted the Oct 5 Upper A
felt challenging on his return from Budapest. **Correction to the earlier volume description:**
bench volume was lower, not higher: Oct 5 was 65×5×4 = 1,300kg across 20 reps, versus Sep 28's
67.5×4 + 60×8,8,7 = 1,650kg across 27 reps. Raw Epley top-set estimates were close (75.8 vs
76.5kg), so top-set strength was effectively maintained, with lower session volume and RIR 0 on
the last Oct 5 set. Given the travel context and early exposure to the TTL bench setup, reassess
next session rather than call this a regression; maintain about 1 RIR on unassisted bench.

## Oct 7 2026 — Lower B / Upper B tracker update
Streamlit remains responsive on port 8502. The newest iCloud export (`yf-tracker-export-2026-10-07 2.json`)
contained 54 workouts; merge added Oct 6 `Lower B · TTL` and Oct 7 `Upper B`, skipped 52 duplicates,
and found no health rows. Health data still ends Oct 6; weekly review is planned after the Oct 7
health entry. Asked again about Oct 6→7 sleep; response is pending.

Lower B · TTL: hack squat 50×10 @2 twice and 50×10 @1, improving from the 50×5 @2 equipment test;
55×5 @0 was below the 8–12 target, so build with 50kg across work sets before increasing. Leg
extension 82×12 @1 improves on the 82×10 test; ab bench moved to 12.5kg for 10,9,9 @1. The export
has the two 68kg curl sets under `Kneeling leg curl iso-lateral (HS)`, but their note says the last
two sets were seated curls; exact exercise label needs Yannick's confirmation before any CSV edit.

Upper B: OHP 40×5 @1 gives raw Epley e1RM 46.7kg vs 45.3kg for the prior 40×4 (about +3%); incline
DB curl progressed from 12.5×9,8,7 to 12.5×10,9,8,7, and the Flame Sport lateral machine added a
rep on each of the first two sets. Rear-delt cable fly is a different logged variation than the
Sep 30 machine, so don't compare loads. The export records both rope overhead triceps (4 sets) and
the optional HS extension (3 sets), which the program defines as alternatives; confirm whether
both were deliberate extra work. No health data or sleep entry was changed in this merge.

## Oct 7 2026 — weekly review and TTL Upper B update
Oct 7 health entry is complete: 72.4 kg, 79.8 cm waist, and 530 minutes of sleep; Move and intake
remain blank for that date. The Oct 6→7 sleep report was fragmented (awake about 02:00–04:00, then
slept until 08:00–09:00); whether the wake involved urination remains unknown. The sleep log records
the duration and timing without guessing the cause.

Weekly Report calculation for Sep 28–Oct 4: nominal WADP averaged −13 kcal/day across seven days,
versus +5 the prior week. Sep 28–Oct 1 averaged a 196 kcal/day deficit; the three Budapest calorie
entries are rough personal estimates and dominate the noisy full-week mean. Weight 7dMA was 72.37
kg (+0.30), waist 7dMA 79.74 cm (−0.06), waist 14dMA 79.77 cm (−0.24); five training sessions vs
four prior, average sleep 6.65h. Hold Deficit=200 and do not compensate for travel intake.

Yannick clarified that ToTheLimitGym Upper B should pair incline DB curls with rope triceps, and
preacher curls with the Hammer Strength triceps extension machine; reverse curls remain paired
with hammer curls. Prepared `yf-tracker-program-v1.8.json` in iCloud with a new `Upper B · TTL`
variant; the shared `Upper B` remains the Basic Fit/home fallback. The v1.8 file has not yet been
imported into the phone app. Oct 7 rope sets remain historically labeled `Overhead triceps` with a
`Triceps corde` note pending any requested CSV correction.

The Oct 6 export has two sets under `Kneeling leg curl iso-lateral (HS)` at 68 kg: 10 reps @1, then
9 reps @1. The note says “Deux Dernière série seated curl 68kg sur machine”; no CSV label change
has been made pending confirmation of the machine. Each tracker export includes the full workout
history stored in the app; the merge script dedupes by date + session, so duplicate history is
expected and safe.

## Oct 7 2026 — correction: venue and export design review
Yannick objected to creating the v1.8 TTL Upper B program before discussing the app's venue
structure. The prematurely created v1.8 JSON was removed from the iCloud folder; no app code or
training CSV was changed for that proposal. The newest phone export still identifies v1.7, though
an import after that export cannot be ruled out without Yannick's confirmation. His planned venue
mix is roughly 60% ToTheLimitGym, 20% Basic Fit, 10% home, and 10% hotels. He wants the correct
working-load reference at each setup without maintaining whole duplicate sessions for each venue.

Code review: the tracker exports all workouts as a portable snapshot (54 workouts / 154 KB in the
latest export; 60 snapshot files total 4.72 MB). `lastSessionsFor` matches exercise name and broad
location, and its references are cached when a session starts. Changing location during a session
changes the saved location but does not refresh the previous sets or weight placeholders. The
home screen lists every full session variant, while its Today shortcut selects by a fixed session
name. The CSV merge skips any existing date/session pair, even if its phone sets were edited; an
automatic overwrite would also conflict with past manual CSV corrections. No new app design was
implemented. Direction for discussion: one five-session program with venue-specific exercise
choices and separate machine-load histories, while free weights can usually use shared history.

## Oct 7 2026 — validated location selection fix
Yannick approved the first small app change: choose the gym before starting a workout and refresh
previous-load references if the gym changes during a draft. Updated `yf-tracker/index.html` source
to add the Train home location selector, persist its choice, and recalculate the in-progress
exercise references and weight placeholders on location changes while preserving typed weight,
reps, RIR and completed-set markers. App source version is v1.7; service-worker cache was bumped
to v8. Program v1.7 and logged workout data were not modified. This is local source only;
Yannick handles the Git deployment. The inline JavaScript passed `node --check`; a focused Node
check verified selection before start, both location switches and entered-set preservation.

Data check against the newest phone export found one recent location mismatch: Sep 28 Upper A is
still tagged `Basic Fit` on the phone, although Yannick performed it at TTL and the training CSV
was already corrected. The app therefore treats its 70 kg pulldown as a Basic Fit reference until
the phone record is corrected. Asked whether Yannick has corrected it since that export; no phone
data correction was made in this code change.

## Oct 7 2026 — planned Copilot handoff
Yannick plans to continue this project in GitHub Copilot inside VS Code. The handoff should direct
Copilot to the repo's `AGENTS.md` and `docs/context/` files, preserve the existing uncommitted work
in both repos, and distinguish the locally prepared tracker app v1.7 from the imported program
v1.7. He is interested in considering Bevel-inspired improvements to the phone app, but has not
selected features or approved a redesign. Continue the venue and export discussion from the
current evidence before proposing code changes.

## Oct 7 2026 - tracker deployment paused for workflow reassessment
Yannick will not deploy the locally prepared location fix yet. Tracking, Streamlit data entry
and the training export pipeline work well; his pain points are full workout variants per venue,
venue selection in the workout flow, and how recent performance at one setup should inform the
working load on returning to another. His pulldown example is TTL at 70 kg versus an older Basic
Fit reference. Reassess the app model before shipping further changes. Preserve the existing
local patch, program v1.7, export format and workout records; no replacement design is approved.

## Oct 7 2026 - Sep 28 phone venue correction prepared
Yannick initially expressed uncertainty about Sep 28's venue, then checked and explicitly
confirmed ToTheLimitGym. Prepared `yf-tracker-location-correction-2026-09-28.json` in the private
iCloud sync folder, containing only Sep 28 Upper A from the newest export with location changed
from Basic Fit to ToTheLimitGym. All six exercises, 19 sets, targets, RIR and notes are preserved;
health is empty and no program config is included. The original full-history export, public app
source and already-correct training CSV were not changed. In-memory import checks passed against
both committed and local app source: one workout replaced without duplication, unrelated records
and program unchanged, Basic Fit pulldown reference restored to Sep 23's 66 kg. Phone import is
still required; a fresh phone export must confirm completion. No app deployment is needed.

## Oct 8 2026 - Sep 28 phone venue correction verified complete
Yannick completed the import and re-exported. Checked `yf-tracker-export-2026-10-08.json`,
exported at 07:15:28 UTC: Sep 28 Upper A appears once and is tagged ToTheLimitGym. Its six
exercises and 19 sets match the correction file exactly. Every other existing workout and the
full program config remain unchanged versus the Oct 7 export. Still 54 workouts, zero health
days and no new workouts. Basic Fit's latest same-venue pulldown is Sep 23 at 66 kg; TTL's is
Oct 5 at 70 kg. No CSV write or app deployment was needed. The local app patch remains paused
while the venue-aware workflow is under discussion; the historical backup was not rewritten.

## Oct 8 2026 - daily health update and sleep report
Reused the existing Streamlit server on port 8502 and verified its health endpoint. The routine
merge of the Oct 8 export added nothing (54 duplicate workouts, zero health rows). Yannick
completed the dashboard update: Oct 7 Move 1,126, intake 2,997 and 6,231 steps imply a nominal
WADP deficit of 129 kcal. Oct 5-7 mean nominal deficit is 128 kcal/day (186, 68, 129).
Oct 8 is 72.4 kg, waist 79.6 cm and sleep 7h22/442min; today's Move/intake remain blank.
Weight is unchanged from Oct 7 and waist is 0.2 cm lower, matching Oct 2. Keep Deficit=200;
recent travel and carried-forward measurements still limit the moving-average interpretation.
Yannick reported a brief 03:00 wake to pee during Oct 7-8. Appended one Oct 8 sleep-log row
with one bathroom trip and left urge/trigger unknown. No training or program change was made;
return to the venue-aware app discussion after the daily review, with deployment still paused.

## Oct 8 2026 - TTL performance review during the 200-deficit phase
Reviewed training CSV records from TTL entry on Sep 28 through the latest session Oct 7: eight
records including the Sep 29 equipment test. Same-venue OHP rose 40x4 to 40x5 at RIR 1; incline
curl's first three 12.5 kg sets rose 9,8,7 to 10,9,8 at RIR 1; Flame Sport's loaded sets rose
2.5x9,8 to 2.5x10,9 at RIR 1. Close-grip row rose from 60x12 to 70x11 at RIR 1, and ab bench
went from 10x12,10,8 to 12.5x10,9,9 at RIR 1. Pulldown rose 70x8,8,8 to 70x9,9,8, but the
last two Oct 5 sets were RIR 0 rather than RIR 1, so not a fully effort-matched improvement.
Bench top-set Epley is nearly unchanged, while logged volume fell from 1,650 to 1,300 kg; dips
at +10 kg fell from 9,7,7 to 7,7,6. HS triceps at 46 kg fell 13 to 12 reps at RIR 1, with four
rope-triceps sets preceding the Oct 7 machine work but not the Sep 30 work. Keep these local
declines visible without treating one differently ordered/post-travel session as systemic loss.
Preacher curl's first set dropped 20x10 to 12.5x10 at RIR 1; the exact apparatus/load convention
is not documented consistently enough to establish comparability. This needs clarification,
not an assumption of regression or an automatic dismissal as a setup change.
Lower A and Upper C have only one full TTL session each, and the incline press was below its
rep target. Lower-machine test improvements include adaptation/load calibration and cannot
establish hypertrophy. Overall performance is mixed but mostly improving or maintained, with
pressing requiring follow-up; no repeated same-setup strength-loss trigger for reducing the
200 setting is established. This does not prove muscle gain or justify staying in a deficit
indefinitely. No data, program or app changes were made for this analysis.

## Oct 8 2026 - preacher-curl equipment clarification
Yannick confirmed that Basic Fit's preacher curl is weight-stack equipment, while TTL's is a
plate-loaded Hammer Strength machine. Same exercise purpose, different resistance/load baseline;
do not compare their displayed kilograms directly. This is a concrete example of why the app
needs equipment-aware references within one workout, rather than duplicated workouts or one
shared weight reference. The existing Sep 30 20x10 and Oct 7 12.5x10 entries are both tagged TTL,
so the cross-venue clarification does not yet establish whether those entries used the same
machine and plate-load convention. Preserve the unresolved comparison; no CSV, phone data,
program or app code was changed. Recorded the equipment fact in the stable training reference.

## Oct 8 2026 - all-five-session venue preview
Yannick requested a visible preview before final app implementation and chose all five sessions
for its scope. Built `assets/tracker-preview/index.html` in the private repo as a standalone,
phone-first extension of the incumbent tracker style. One workout selector resolves venue-specific
exercise blocks; equipment histories show venue and machine provenance. Unknown equipment has
no borrowed load. Separate in-memory drafts preserve entered sets when switching venue/equipment,
with confirmation before leaving populated drafts; logging, rest timers and sample finishing work.
All records are illustrative, with no persistence, network requests, live data reads or exports.
TTL Upper B pairings and home/hotel choices are concept demonstrations, not program approval.
Focused model/browser checks passed all 10 TTL/Basic Fit configurations, draft safety and unknown
equipment, with no overflow at 320/390/768/1440px. A fresh image-capable reviewer inspected the
mobile, desktop, preacher history, lower and hotel captures and found no material concept blockers.
The specialized review agent could not display images; the independent image-capable pass replaced
that unavailable capability, without regenerating valid captures. Scoped product/design records
and a development brief accompany the preview. No public tracker, actual program, CSV or export
format change was made; deployment and final implementation remain paused pending feedback.

## Oct 8 2026 - improvement plan approved; preview logging safety iteration
Yannick liked the preview, agreed with the weaknesses identified and approved continuing the
improvement plan. The immediate agreed next step was the private preview's finishing behavior,
explicit load conventions and RIR display, with production migration and export changes subject
to separate history-preservation gates. Implemented venue-separated drafts even for shared
free-weight references, finish summaries across all equipment used in the same workout/venue,
valid unticked-set inclusion and incomplete-row blocking with a return path. Temporary saved
workouts include venue, equipment identity, convention and RIR; no existing history is relabeled.
Unconfirmed setups/conventions require resolution before entry; changing convention makes a new
baseline, leaving raw old records intact. RIR zero and unknown are distinguished in references,
history and summaries; charts do not imply comparability for unconfirmed historical units.
Added dependency-free `assets/tracker-preview/checks.cjs`. All nine checks pass, including
previous sample-record immutability and an independent review's RIR-only removal edge case.
Isolated browser tests pass all ten TTL/Basic Fit configurations and 320/390/768/1440px layouts,
with no errors or external requests. The reviewer scored its one reported fix resolved after
the repair and an awaited cancellation test. Updated the existing scoped design/product brief.
No public tracker source, actual program, CSV, phone export or correction JSON was changed.
Next: operational supersets and conservative unavailable-equipment substitutions, then tested
production persistence/mapping and full-history export/restore/rollback on a separate history copy.
No production-history guarantee or deployment approval is claimed from synthetic preview tests.

## Oct 8 2026 - compact references, misleading Home dates and pending Upper B overhaul
Yannick requested removal of RIR from the compact `Last on this setup` section and questioned
an Oct 5 reference while viewing Upper B/Home. The date came from invented preview fixtures,
not a real phone/Home workout. Replaced calendar-like fixture dates with explicit sample visits,
recorded their source venue and separated local-setup references from shared free-weight context.
Another venue's machine history cannot become a local reference. Compact weight/reps no longer
include RIR; detailed history, inputs and finish summaries still retain it. Thirteen focused
regressions pass, including Home provenance and cross-venue machine fallback prevention.
Yannick also confirmed that Upper B will be revised overall after the app improvements, beyond
the earlier TTL-pairing proposal. Record this as a pending program review, not a new active
version: program v1.7, historical Upper B logs, public app, CSVs and export format are unchanged.

## Oct 8 2026 - remaining app work completed in isolated review build
Yannick approved finishing all remaining app work for a single review, then interrupted because
execution took too long and requested a direct finish without restarting. Completed the private
build at http://127.0.0.1:8503/: superset A/B rounds with rest after the pair, guarded substitutions,
skipping/restoring/custom exercises, conservative first-set guidance, notes, dated draft recovery,
isolated IndexedDB persistence and review-only offline PWA cache. The installed public app and
active program remain untouched. No data is baked into the public repo or served from its CSVs.
Full-history import/export preserves original workouts, health and program; optional review
metadata retains settings and mappings. Legacy setup matching is explicit, not inferred silently.
Tests compared the actual Oct 8 backup's 54 original workouts exactly through import/export,
appending a temporary future-dated review workout, restore/reload and checkpoint recovery.
The merger ran only with --dry-run; original source SHA stayed unchanged and no CSV was written.
The repeatable suite now passes 28 checks with that backup. Hosted offline reload also passed.
A fresh review found three material issues (active draft restore, conflicting metadata poisoning
export, hidden superset recovery); all were fixed and the verdict pass marked all three resolved.
Physical iPhone validation and deployment remain manual gates. Older apps ignore the optional
review metadata, so retain the full review backup for drafts/equipment recovery. Overall Upper B
revision remains pending after the app review; no new program file was created. User preference:
keep execution bounded and updates direct; do not repeatedly reopen broad review or feature scope.

## Oct 9 2026 - tracker app v2 deployed; Upper B/C revised; full-history review

The venue-aware review build became the production tracker (v2.0, deployed Oct 9; v2.1 prepared
with the Upper C revision). Training only: no Entry/Trends tabs (health stays in Streamlit), no
demo data, one-time import of the latest full export into a new database (`yf-tracker-v2`); the
v1.x data stays untouched, so reverting the commit restores the old app. Program now lives in the
app code; updates ship via push and the in-app "New version ready" banner. Imported records link
automatically to a setup when venue and logged name identify exactly one machine. Export: history
icon → Export full backup → Save to Files → iCloud/yf-tracker; same filename pattern for the merge.
Upper B and Upper C revised per Yannick (see `02_training_program.md`). Oct 9 `Upper C · TTL`
merged with corrected labels (Iso-Lateral Row, Front Lat Pulldown, pec fly machine split); the
one-off bent-over row trial is not logged. HS back machines are logged per side; TTL pec fly is a
weight stack. Full-history review Jul 19–Oct 9: strength index ~+8% during the cut, weak spots in
side/rear delt and abs volume and flat incline press/lateral raise. Oct 9 daily review: Oct 8
nominal deficit 54 kcal; Oct 5–8 mean 109; hold 200. Sleep Oct 8→9: 7h25, no wake or pee.

## Oct 10 2026 - daily review
Oct 10 morning: 72.0 kg, 79.5 cm (new waist low), sleep 8h00 perfect, no wake or pee. Oct 9 Move
was first saved as 3,112 (equal to the Apple total, giving an absurd 2,020 kcal deficit);
Yannick corrected it to 1,223 → nominal deficit 131 kcal; Oct 5–9 mean 114. Deficit target is 100
(since Oct 9); impact review planned Sunday Oct 11 / Monday Oct 12. No new tracker export.

## Oct 10 2026 - Lower A merged, cycle 12 closed, tracker v2.2
Yannick's tracker feedback: timer fixed; weighted jackknife replaces the oblique machine on both
TTL leg days; weight boxes of unconfirmed plate machines were locked (known TTL machines now start
with a convention); export was hard to find; iOS auto-zoomed on fields. v2.2 (prepared, user to
push): labelled Backup button with an unexported counter and an export prompt after each save,
16px fields, stale idle draft dates cleared on foreground (cause of the Lower A dated Oct 9), and
TTL load conventions per Yannick (per side: HS back machines, HS shoulder press, Flame Sport;
total: HS triceps extension, preacher, belt squat, hack squat, glute drive, ab bench). Lower A
merged as 10/10/2026 with `Weighted jackknife` (backup made; CSV +17 rows). Cycle 12 = Oct 5–10,
the first complete pass at a single gym (TTL).

Later Oct 10: Yannick replaced the kneeling iso-lateral curl with the seated leg curl in TTL Lower B
(Lower A keeps the lying curl) and kept the abs plan untrimmed. Oct 6 Lower B CSV rows 3-4 (68×10,
68×9) relabelled `Seated leg curl` with orders renumbered (backup made); tracker v2.2 also gained
a TTL seated-curl setup, repairs the stale Oct 9 Lower A date in saved state/imported files, and a
registry for retired exercises still offered in the change-exercise menu (kneeling, oblique,
hammer, D.Y. row, high row). Bevel reviewed (free core features; Pro $99.99/yr not worth it):
analysis ideas go in Streamlit, not in the tracker.

Oct 10 (Streamlit): added a Training section to the Weekly Report and its HTML download (cycle
status, session list, hard sets per muscle versus prior week and prior 4-week average, progress
and PRs versus each exercise's previous time, venue-aware) via `frontend/utils/training_metrics.py`
with tests in `tests/test_training_metrics.py` (10 new, all passing with the existing 4). Verified
against the real log: week Sep 28 = cycle 11 closed (7 sessions incl. 2 TTL test extras), week
Oct 5 = cycle 12 complete, 93 hard sets, 3 PRs. Not yet committed.
Same day Yannick said he mainly uses the Analytics Dashboard and Deep Dive, not the Weekly Report,
so the training view was added to both (compact block on the dashboard, four-tab deep dive).

## Oct 11 2026 - daily review
Oct 11 morning: 72.0 kg, 79.5 cm (same as Oct 10), sleep 7h10, no wake or pee. Oct 10 completed at
Move 1,194 / intake 3,084 = nominal deficit 110; Oct 5–10 mean 113. Streamlit restarted Oct 10
(old process since Sep 15 served stale code; a second older instance still runs on port 8501).
No new tracker export (newest is the Oct 10 file with the stale-dated Lower A, already merged
corrected; do not merge it again).

## Oct 12 2026 - Upper A merged (cycle 13 opens), daily review, program-change question
Upper A (TTL) merged from the first v2.2 export (15 rows, backup made). Oct 11 completed at Move
1,389 / intake 3,204 = nominal deficit 185; Oct 5–11 week mean 123. Oct 12 morning 72.0 kg, 79.5
cm, sleep 8h21 (wake/pee detail not yet given). Yannick asked what to think of changing the
program after 12 weeks and noted Upper A took ~70 min for 15 logged working sets.

Oct 12 weekly review (Oct 5–11): hold Deficit=100 for two more clean weeks, decide the step to 0
on Oct 26. Oct 11→12 night: perfect, no wake or pee (8h21). Program: Yannick decided to keep it
as is after discussing options (delt supersets, back trim, shorter accessory rests were offered
and parked; revisit after two more cycles).

## Oct 13 2026 - Lower B merged, abs pain reported
Lower B (TTL) merged from the Oct 13 export (10 rows, backup made). Oct 12 completed at Move 1,098
/ intake 3,005 = nominal deficit 93. Oct 13 morning 72.0 kg, 80.0 cm (+0.5), sleep 7h10. Yannick
reported abdominal pain after Upper A that the lat pulldown movement triggers; no abs trained on
Lower B. `Leg curl assis` and `Seated leg curl` are now treated as one exercise in the Streamlit
analytics (`EXERCISE_ALIASES`).
Oct 13 follow-up: abs soreness gone by Oct 13 (heavy DOMS after Upper A, not an injury); night
Oct 12→13: one wake to pee, expected per Yannick. The Oct 13 hack squat used a different machine
and a new hand position, annotated in the CSV note column (backup made) and in the report's
caveat column.

Oct 14: Oct 13 completed at nominal deficit 97. Morning 72.5 kg / 79.5 cm, sleep 7h54, night wake
with stomach pain (likely a heavy beef dinner, per Yannick; if it recurs after ordinary meals,
mention to a doctor). No new tracker export; Upper B planned later.

Oct 14: body fat estimated at ~13% (formulas anchored to July's US Navy ~14% give ~12; Yannick's
visual check says 13–14%). Goal ~12%. No change to the 100 deficit before the Oct 26 review.

## Oct 15 2026 - Upper B merged (cycle 13 at 3/5)
Upper B (TTL, new layout) merged from the Oct 14 export (28 rows, backup made). Oct 14 completed at
nominal deficit 139 (Move 929 / intake 2,790). Oct 15 morning 72.1 kg / 79.3 cm (waist low), sleep
6h21. Cycle 13: Upper A, Lower B, Upper B done; Lower A and Upper C to do.
Oct 15: short night (6h21) was a late bedtime; the next night will be short too (7:41 train).

Oct 16: Oct 15 dinner out (Indian restaurant, two rum cocktails); intake entered 2,500, Claude's
estimate ~3,000 (range 2,630–3,300). Morning 72.1 kg / 79.6 cm, sleep 5h53 (early train).
Oct 16: Yannick revised the Oct 15 intake to 2,800 (second cocktail very light, naan small) → nominal deficit −93.

## Oct 16 2026 - training plan and a proposed 2,000 kcal "reverse diet"
Plan: Sat Oct 17 rest; Sun Oct 18 Lower B, then Upper C, then Upper B (a new cycle; cycle 13 stays at
4/5 with only Lower A undone after the Oct 16 Upper C). WADP has run 94 days (since Jul 14); Jul 14–Oct 15 averages:
intake 2,954, Move 1,039; last 28 days intake 2,977, nominal deficit only 53 but weight MA7 −0.79
kg (implied real deficit ~220, implied maintenance ~3,200). Yannick, bored of WADP, proposed 10–15
days starting at 2,000 kcal/day regardless of activity, +100 every 3 days only if losing weight.
Claude's analysis: that is a ~1,000 kcal/day cut (≈ −3 kg on the scale in 15 days, ~1.5 kg/week,
red tier of the protocol), not a reverse diet; a real reverse starts at current intake (~3,000)
and rises. Decision pending; the Oct 26 review stays the default.

## Oct 18 2026 - Upper C (Basic Fit) merged; Paris days logged
Oct 16 Upper C at Basic Fit merged from the Oct 16 export (partial session, backup made). Oct 16–17
were uncontrolled Paris days (nominal −79 and +68, 19k steps each); morning Oct 18 72.7 kg / 79.6
cm / 8h47. Weekly review planned Oct 19 (week Oct 12–18).
Correction (Oct 18): cycle 13 = Upper A, Lower B, Upper B, Upper C = 4/5, only Lower A missing; the earlier 3/5 notes predate the Oct 16 Upper C.
Oct 18: Lower B (TTL) merged from the Oct 18 export (10 rows, backup made); it opens cycle 14; seated curl hit the top of its range.

## Oct 19 2026 - weekly review (Oct 12–18)
No dial change. Nominal deficit 47/day with three uncontrolled days; waist stable at its lows,
weight steady; 5 sessions, 76 hard sets, 13 lifts up. Oct 18 Move 1,812 / intake 3,710 (nominal
+102). Pending: choose flexible days for the "5+2" plan, and abs/delt volume was low this week.
Oct 19: Upper C (TTL) merged from the Oct 19 export (cycle 14 at 2/5, backup made); strong progress on both back machines and the incline press.
Oct 19: Yannick skipped the lateral raise/face pull finisher on Upper C deliberately because Upper B (shoulders/arms) is the next day; not a time or adherence gap.
Oct 20: Oct 19 intake 2,900 (Greek restaurant dinner ~1,200 estimated by Yannick) → nominal −69; morning 72.7 kg / 80.0 cm / 7h11; no new export yet (Upper B today).
Oct 20: Yannick plans a clean week (Oct 20–25) with no flexible days; Upper B later today.
Oct 20: Upper B (TTL) merged (cycle 14 at 3/5, backup made); arm and delt work up on Oct 14; reverse curl not logged.
Oct 21: Oct 20 completed at nominal deficit 201 (intake 2,946 vs target 3,047); morning 72.2 kg / 79.5 cm / 7h08 (the 72.7 plateau and the 80.0 waist were food/water noise). No new export since Upper B.
Oct 22: Oct 21 rest day at nominal deficit 92 (intake 2,568 vs target 2,560); morning 72.2 kg / 79.4 cm (waist low) / 8h18; no new export.
Oct 22: 30-day trend check — weight flat, waist −0.08 cm/wk at a realized nominal deficit of 39; strength accelerating; real deficit ≈ nominal (the earlier ~220 estimate is superseded). Choice pending: hold 100 + flexible days vs 200 on clean days with 1–2 planned flexible days.
Oct 22: Yannick shared the plan: Thailand from Nov 8 for ~1 month (train nearly daily, waist tracked, weight less reliable), then Christmas; goal 12–13% BF year-round, stronger, small recomp-cut in January.
Oct 22: Yannick agreed to run Deficit 200 for 1–2 weeks (to ~Nov 7) with 1–2 planned flexible days per week, then maintenance in Thailand; he will enter data on his Mac there; no travel mode wanted. `CURRENT_DEFICIT_KCAL` set to 200.
Oct 22: Upper A (TTL) merged from the Oct 22 export (cycle 14 at 4/5, only Lower A left; backup made); bench, pulldowns and dips up.
Oct 23: Oct 22 (first 200-dial day) completed at nominal deficit 144; morning 72.2 kg / 79.5 cm / 7h03; no new export.
Oct 24: Lower A (TTL) merged from the Oct 23 export (backup made) — cycle 14 complete (5/5); Oct 23 completed at nominal deficit 135; morning 72.2 kg / 79.6 cm / 6h23.
Oct 24: Yannick will stop barbell back squats (back pain the day after, every time) and use the belt squat; Oct 24 short night was a late bedtime.
Oct 24 (clarification): the back squat comment is only a light chat reminder (mild soreness, not limiting); no change to the program or app; on the Asia trip he does whatever is available for Lower A.
Oct 25: Oct 24 completed at nominal deficit 137; morning 71.7 kg (lowest) / 79.3 cm / 9h20; no new export.
Oct 25: next cycle is 15 (Mon Upper C, Tue Lower B, Wed Upper B, Thu rest, Fri Upper A, Sat Lower A); no training today (rest/basketball); weekly review tomorrow.

## Oct 26 2026 - weekly review (Oct 19–25)
Keep Deficit=200 to ~Nov 7. Week nominal deficit 81 (days on the dial ~142; Greek dinner day and a
do-nothing rest day with Move 253 pulled it down). 7 PRs, no regression signals; waist/weight at
lows (79.3 cm / 71.7 kg fresh readings). Oct 26 morning sleep 5h53.
Oct 26: poor sleep; Yannick will target a 100–200 deficit, feels close to last year's cut look and wants a properly managed bulk later to add muscle.
Oct 26: Upper C (TTL) merged from the Oct 26 export (cycle 15 at 1/5, backup made); pulldown and pullover progressed.
Oct 26: the machine Yannick used for 'bent row with chest support' is the chest-supported T-bar row; added as an optional Upper C (TTL) exercise in tracker v2.3 (prepared, not yet pushed; exports as `T-bar row (optionnel)`).
Oct 27: Oct 26 completed at nominal deficit 86 (used the 100 end after a poor night); morning 72.1 kg / 79.4 cm / 8h33; no new export.
Oct 28: Oct 27 completed at nominal deficit 146; morning 72.1 kg / 79.4 cm / 7h50; planned Lower B not in an export yet.
Oct 28: Lower B (Oct 27) merged from the Oct 28 export (cycle 15 at 2/5, backup made); abs back on Lower B.
Oct 28: full cut analysis (May 25–Oct 25) and calibration discussion; decided to keep WADP unchanged, calibrate the dial monthly by chat on request, and not build a Streamlit Calibration tab; Yannick estimates intake logging error at 1–5%.
Oct 28: Upper B (TTL) merged from 'yf-tracker-export-2026-10-28 2.json' (cycle 15 at 3/5, backup made); reminder: rope pushdown now 46 kg after adding a 2.5 kg plate.
Oct 29: Oct 28 completed at nominal deficit 171; morning 72.1 kg / 79.2 cm (waist low) / 6h46; rest day.
Oct 30: Upper A (TTL) merged from the Oct 30 export (cycle 15 at 4/5, backup made); bench moved to 67.5 kg. Oct 29 intake 2,500 was an estimate (dinner at a friend's); morning 72.1 kg / 79.4 cm / 5h57.
Nov 1: Oct 30 and Oct 31 entered (nominal deficits 56 and 145); Nov 1 morning 72.1 kg / 79.5 cm / 7h27; Lower A not in an export yet (cycle 15 at 4/5).
Nov 1: Yannick skipped Lower A (cycle 15 closed 4/5); tentative week Nov 2–5: Upper C, Lower B, Upper B, Upper A; weekly review tomorrow; flat weight explained by two heavy restaurant dinners.

## Nov 2 2026 - weekly review (Oct 26–Nov 1)
Hold the 200 dial to ~Nov 7. Week nominal deficit 66 (153 excluding the Oct 30 dinner day, re-estimated at 3,600 kcal). Waist/weight still drifting down, 6 PRs; legs volume low (Lower A skipped). Morning Nov 2: 71.6 kg / 79.4 cm / 7h45.
Nov 3: Upper C (Nov 2) and Upper B (Nov 3) merged from the Nov 3 export (cycle 16 at 2/5, backup made); T-bar row now logged as 3 sets (20/22.5/25 kg).
Nov 3: Nov 2 completed at nominal deficit −145 (stressful day, rice noodles estimated, intake 3,330 after Yannick's correction); morning 72.5 kg / 80.5 cm / 5h05, read as water + stress, no change to the plan.
Nov 3: added the earlier T-bar row sets to the training CSV (Oct 9 15x12; Oct 26 20x12 and 20x13 @RIR2, backup made); the Oct 30 set at 15 kg stays note-only (no reps). Yannick wants to do the T-bar row more and more; adding it to Upper A (tracker v2.4) is an open idea.
Nov 3: yf-tracker v2.4 prepared (not pushed): optional T-bar row added to TTL Upper A after the close-grip row; sw cache yf-tracker-v14; checks pass. Yannick to commit/push.
Nov 4: Nov 3 completed at nominal deficit 389 (Move 1,008, intake 2,619, rebound after the Nov 2 surplus); Nov 2-3 two-day average nominal 122. Morning 71.5 kg / 78.9 cm / 8h09 (lowest waist ever recorded, lowest weight since Jan 6 2026, water bump fully unwound). No new tracker export since Nov 3.
Nov 4: Lower B (TTL) merged from the Nov 4 export (cycle 16 at 3/5, backup made): hack squat 77.5x8/8/5/2, seated curl 73x11/9/9 (PR), leg extension 86.5x11/10/8, jackknife 40x7/9/6, only one ab bench set logged. Upper A and Lower A remain before Thailand.
Nov 4: Yannick confirmed Lower B abs were one ab bench set and no leg raise. Plan: Upper A Thu Nov 5, probably no Lower A this cycle (cycle 16 would close 4/5, Lower A missing for the third cycle), rest Nov 6-8, Thailand from Nov 8.
Nov 4: Yannick: in Thailand/Malaysia from Nov 16 (was Nov 8), and training 5 times a week may be hard from now on. Deficit end date and Nov 8-15 plan to be confirmed.
Nov 4: Yannick will try a normal 5-session cycle Nov 8-15 at home. Tentative: Mon Nov 9 Lower A (closes cycle 16 5/5), Tue Upper C, Thu Upper B, Fri Lower B, Sat Upper A; dial 100-200 to ~Nov 15 (proposed), maintenance from Nov 16.
Nov 9: weekly review Nov 2-8 with interpolated gaps (Nov 5-8 intake/weight untracked, sugar weekend): week nominal about -208/day central (range +67 to -351), Upper A (Nov 5) and Upper C (Nov 9) merged from the Nov 9 export (cycle 16 closed 4/5, cycle 17 open 1/5, backup made); Nov 9 morning 72.4 kg / 79.8 cm / 6h59.
Nov 9: Yannick gave the day detail for Nov 5-8 (Thu ok, Fri and Sat big sugar days, Sun less); central week nominal revised to about -265/day (range -122 to -450). Plan: Upper B Nov 10, Lower B Nov 11, rest Nov 12, Upper A Nov 13, Lower A Nov 14, rest Nov 15; Upper C of Nov 9 is already merged.
Nov 10: Nov 9 completed at nominal deficit +227 (Move 1,325, intake 3,098); morning 72.0 kg / 79.5 cm / 6h19; no new export (Upper B planned today).
Nov 10: Upper B (TTL) merged from the Nov 10 export (cycle 17 at 2/5, backup made): incline curl 15x8 and rope pushdown 50x10x3 PRs, triceps extension 53x10/9, shoulders flat, reverse curl skipped. Next: Lower B Nov 11, Upper A Nov 13, Lower A Nov 14.
Nov 11: Lower B (TTL) merged from the Nov 11 export (cycle 17 at 3/5, backup made): hack squat 75x8/8/8/5, seated curl 73x12/11/11 (PR), leg extension 89x10/9/8, two ab bench sets. Nov 10 completed at nominal +342 (Move 1,145, intake 2,803); morning 71.6 kg / 79.0 cm / 7h20 (back at the clean baseline). Next: rest Nov 12, Upper A Nov 13, Lower A Nov 14.
Nov 12: Nov 11 completed at nominal +299 (Move 884, intake 2,585); morning 71.6 kg / 79.5 cm / 8h18; no new export (Lower B already merged Nov 11). Rest day; Upper A Nov 13, Lower A Nov 14.
Nov 13: Nov 12 (rest) completed at nominal +74 (Move 674, intake 2,600); morning 71.6 kg / 79.4 cm / 6h00. New plan: rest Nov 13, Upper A Nov 14, Lower A Nov 15, travel Nov 16, then holiday (training may change).
Dec 6: (trip Nov 16–Dec 5 over; its data not entered yet.) Program redesign saved as program v3 (4 sessions) in 02_training_program.md, not built in the app: Upper A → Upper B → Lower B → Upper C weekly, Lower A removed, cable laterals 3×/week, delts/arms up, rest max 2:00. Next: 6-8 week cycle design, then the long session (data update + imputation, then build v3).
Dec 6: No planned cycles (data-driven stall rule instead, written in 00_START_HERE training section). Very conservative bulk from late Dec / early Jan using the WADP bulk-transition rules (B1 +100, then B2 +150-200); January recomp-cut dropped.
Dec 6: Bulk ramp set by Yannick: Deficit 100 for 1 week (just before/after Christmas) → Deficit 0 for 1-2 weeks (on the 7-day weight average) → surplus 100 while lifts improve and weight trends up; B2 +150-200 not planned; weekly reviews done together. Stall rule: 3 exposures = watch flag only, threshold to calibrate. App: history is per equipment setup (gym + exercise key), not per session, so v3 keeps past weights/reps if it reuses the keys; cable laterals need their own setup and export name (notes in 02_training_program.md). Data entry planned Dec 7.
Dec 7: Trip data entered from the Apple Health export (export 2.zip, streamed from the zip; disk was full): 23 rows Nov 14 → Dec 6 appended + Nov 13 blanks filled (steps/burned/move). Steps = higher of Watch vs iPhone per day (export can't reproduce Health's merge; ±8% vs manual entries); sleep/Move/burned validated on Nov 5-12. Weight/waist only on measured days (Nov 15, 20, 21, 30, Dec 4-6; Nov 30 70.25 stored as 70.3); consumed blank for all trip days (imputation next). Nov 17 = flight, no sleep (0). Nov 28 = sick all night and day, did nothing (sleep blank, low Move is real). Dec 7 not added (weight 70.5, waist 80.0, sleep 422 to enter tonight).
Dec 7: Trip reading (Nov 16 – Dec 5, from the Apple Health export). Steps 16,640/day vs 8,460 at home, but Move 833 vs 906 and burned 2,726 vs 2,795 (walking replaced gym energy). Sleep 7h11 vs 7h08 (same); deep 40 vs 45 min, awake 25 vs 17 min. RHR 52.6 vs 49.7 (week 1 55 → week 3 50; Nov 17 flight and Nov 28 sickness are the outliers), HRV 53.8 vs 55.5 (56.7 without flight/sick days). Home-scale weight 71.2-71.6 (Nov 11-15) → 70.1/70.5 (Dec 6-7) ≈ −1 kg; waist 79.4 → 78.3/80.0 ≈ flat → likely mostly water/glycogen, check the rebound over Dec 7-20. [Corrected Dec 9: the Nov 30 and Dec 4-8 weights were NOT home scale, see Dec 9.] Training (Yannick): 10 sessions = chest/back 4, shoulders/arms 4, legs 2; volume and execution focus; no barbell bench (no setup). Not logged in the app. Expect bench and legs slightly down at the first sessions back. Imputation (filled file, not the raw CSV) postponed.
Dec 8: Back home; daily data entry resumes Dec 9. Lower B v3 validated in Yannick's order: hack 4 → seated leg curl 4 → leg extension 3 → Bulgarian 3/leg → barbell shrug 3 → ab bench crunch 3 (20 sets). App update deferred until Upper B and Upper C are validated; first v3 training (Upper A) Wed Dec 9 logged in the old app Upper A (cable laterals as a "Different equipment" setup, pec fly via custom replacement) — clean up at merge.
Dec 8: Upper B v3 validated (Yannick's choices): Smith seated shoulder press 3×8-12 (HS shoulder press = TTL alternative) → cable lateral 5 → rear-delt machine 4 → superset incline curl 3 + rope 3 → HS triceps 3 → preacher 3 (24 sets, ~55 min); OHP and reverse curl removed. Shrugs once a week only: Lower B 3 → 4 sets (he didn't want shrugs the day after Lower B). Set counts may change by feel. Remaining: Upper C, then the app build.
Dec 8: Program v3 fully validated. Week = Upper A → Lower B → Upper B → rest → Upper C → rest → rest (his order). Upper C: Iso row neutral/tucked → incline DB press → cable lateral → face pull → cable upright row (2nd trap exercise) → SS incline curl 4 + overhead rope triceps 4 → hammer curl → DB wrist curl (29 sets; arms 2 sets for 2 weeks). Lower B + optional DB stiff-leg deadlift 3 after the Bulgarian. Weekly: side delts 11, rear 7, traps 7, biceps 13, triceps 10, chest 11, back 11, quads 10, hamstrings 4-7. App: keep the 5 former sessions, add the 4 v3 sessions under new names; build next.
Dec 8: Iso-Lateral Row in Upper C v3 stays as before (overhand, elbows wide, same history, goal: beat 45 kg); the neutral/tucked proposal is dropped.
Dec 8: Built tracker v2.5 (yf-tracker, uncommitted until Yannick pushes; sw cache v15): Program picker (v3 · Shoulder focus default, v2 · Upper/Lower keeps the five old sessions), v3 sessions export as "Upper A v3" etc., Next up (session after the last saved v3 workout; manual picks win until the next save), Upper C v3 arm ramp (2 sets for the first 2 saved Upper C v3, then 4/4/3/3), new setups: cable lateral, Smith press, cable upright row, DB wrist curl, DB stiff-leg, face pull and overhead rope at TTL. All app checks pass; real export round-trip: 76 workouts unchanged. Dashboard: program-aware cycles (v2 = 5, v3 = 4), upright row → Traps; 77 tests pass.
Dec 9: First v3 session merged (Upper A v3, TTL, 68 min, 20 sets; export AirDropped because iCloud storage is full, so iCloud exports won't sync until Yannick frees space). Context: jet lag, ~2 h sleep the night of the flight then ~6 h. Pulldown 70×10/8 + 60×10×2 and dips +15×5/4 ≈ −5% vs Nov 5; bench 60×5 ×2 @RIR1 ≈ −14% (5 weeks without barbell bench + v3 order: dips now before bench); T-bar wide handles 20×12/12/10 (RIR 3/2/1, go 22.5); cable lateral baseline 2.5×17/12/13. Treat as a context-affected exposure for the stall rule, not a stall. Pec fly set 2 done with DBs (machine taken) → added as 'Écarté haltère pec' 15×12, RIR blank.
Dec 9: Scale correction (Yannick): Dec 9 = first home-scale weigh-in since the trip; Nov 30 and Dec 4-8 weights came from other scales and are not comparable with home-scale data. Home scale: 71.2-72.4 (Nov 9-15, mean ~71.7) → 71.2 (Dec 9, morning after a big return-day eating day). Waist (same tape) 79.0-79.8 before → 77.8-80.0 on the trip → 79.5 (Dec 9, inflated by that eating day). So the trip was about maintenance; the Dec 7 '−1 kg' was mostly the scale. Weight trend analyses (7-day averages, the Christmas Deficit 100 → 0 ramp) should use home-scale data only, i.e. from Dec 9; first clean 7-day average on Dec 15.
Dec 9: Nutrition (Yannick): maintenance until after Christmas, intake untracked for now (busy return); CURRENT_DEFICIT_KCAL 200 → 0. Bulk start (and any short cut before it) decided together at a weekly review after Christmas; Claude's input: no cut by default, January waist check (straight to the ramp vs 2 weeks at Deficit 200 first). Not an app rule.
Dec 10: Lower B v3 merged (TTL, 16 sets; export synced via iCloud this time). Deliberately light (Yannick: felt weak, still jet-lagged): hack 60×5 ×4 @RIR1-2 done 3rd, after leg curl and leg extension (app order not followed), leg curl 68×10 then 61×10 ×3, leg extension 77.5×12/12/10, DB stiff-leg 15 kg/DB ×10 ×3 @RIR2-3 (first baseline), ab bench 15×12 ×2; Bulgarian and shrug skipped. Context-affected exposure (jet lag + lighter by choice + changed order), not a stall and not a baseline for hack/curl/extension. Next Lower B: hack first, as programmed.
Dec 11: Upper B v3 merged (TTL, 25 sets; iCloud sync). Smith 20 kg plates ×7/7/6 @RIR1 (TTL bar 13.6 kg = 30 lb, real load 33.6); cable lateral 2.5×17/17/15/15 (all ≥15 → next step up); rear delts: 2 double-pulley cable-fly sets 3.75 kg/side ×14/12 (logged under the machine in the app → split in the CSV into 'Rear delt cable fly') + machine 56.5×7 @0, 47×10 (pre-fatigued); incline curl 12.5×10/8/8/7 (sets 2-4 with shoulder support = stricter, new baseline); HS triceps 53×8/7/6; preacher 12.5×12/10/8; rope 30×15/12/12/12 = strict-form baseline (Oct-Nov 46-50 kg likely another station). Program change (Yannick): Upper B TTL rear delts = cable fly 2 + machine 2 (all 4 on one if the other is taken) → tracker v2.6 (sw v16). CSV: Oct 7 TTL 'Rear delt cable fly' 54 kg rows relabelled 'Rear delt machine' (Yannick: it was the machine). Still some jet-lag carry-over (HS triceps −2 reps).
Dec 12-13: Upper C v3 not trained (skipped by Yannick); cycle 18 closes with 3 of 4 sessions. The arm ramp still applies to the first Upper C v3.
Dec 14: New cycle (19) started with Upper A v3 (TTL, 19 sets; iCloud sync). Pulldown 65×12/9/8 (vs 70×10/8 + 60×10 ×2 on Dec 9: same level; pre-trip 70×12/10/10 Oct 30; 12 on set 1 → 70 next); dips +10×8/7/7 (steadier than 15×5/4 + 5×8); T-bar 25×10 ×3 (+5 kg vs Dec 9, but below the pre-trip 27.5×10 of Nov 9; widest handles in v3); bench 60×5 ×3 (all three sets at 60 now; next aim 6 reps); cable lateral 5×6 then 2.5×17/15 (2.5 → 5 kg doubles the load: one 5 kg set first until it reaches 10 reps); single-arm pulldown 50×12/10 (same as Dec 9; pre-trip 56×12-13; try 55); pec fly machine taken again → one dumbbell set 20×8, relabelled "Écarté haltère pec" in the CSV. Tracker v2.7 built (pec fly ↔ dumbbell fly swap; sw cache v17), not live until Yannick pushes.
Dec 14: Tracker v2.7 pushed and verified live. Reviewing it found an older bug it exposed: swaps and skips stuck to every later workout of that session and gym. Fixed in v2.8 (saving a workout clears its own swaps and skips; sw cache v18; 47 checks pass, real-export roundtrip 80 workouts unchanged), not live until Yannick pushes.
Dec 14: Calorie intake tracked again from Dec 10, but as estimates (Yannick: eating out, ingredients not weighed at home), so less accurate than before the trip. Read Dec 10+ intake as approximate (restaurant and unweighed meals usually come out low); the home-scale weight and waist trend is the check during maintenance.
Dec 14: Correction (Yannick): T-bar did not go up; pre-trip best 27.5×10 (Nov 9). All Upper A pulls are ~5-10% under pre-trip too (pulldown 70×12/10/10 → 65×12/9/8, single-arm 56×12-13 → 50×12/10), not only bench and dips: a general dip after the 5-week break, 2nd session back. Earlier comparisons wrongly used Dec 9 as the reference. Yannick: on the chest-supported T-bar he runs out of breath after some reps (chest pressed on the pad); try pad position + breathing at the bottom first; if breath still ends sets before the back is near failure, trial the wide-grip seated cable row.
Dec 14: Plan (Yannick): Upper A v3 today = last TTL session of 2026. Leaves for the south Sat Dec 19, trains at Basic Fit over Christmas (app venue "Basic Fit": wide-grip seated cable row by default in place of the T-bar, as the v3 BF layout already does). T-bar pad-position + breathing trial deferred to January back at TTL. Yannick takes his home scale south, so Christmas weigh-ins stay comparable (no scale break, unlike the Nov-Dec trip).
Dec 14: Main-lift analysis (e1RM, dashboard rules: bench unassisted from Sep 10, dips incl. bodyweight, machines TTL-only). Pre-trip, during the cut: OHP +26%, incline curl +22%, dips +11%, wide pulldown +10%, single-arm +8% to their Oct-Nov bests; bench flat (81 → 82 e1RM, Sep 10 → Nov 5) and incline DB press flat since its Aug 14 best. Post-trip vs pre-trip best: bench −14% (after dips in v3), single-arm −13%, incline curl −12% (stricter form), wide pulldown −7%, dips −6%, hack −29% (light by choice, Dec 10). Correction: earlier claim "bench 62.5×8 Jul → 70×5 Nov" used assisted July sessions; unassisted bench was flat Sep-Nov.
Dec 15: Lower B v3 at TTL too (so TTL continues until the trip south on Sat Dec 19). Hack first as planned: 60×8 ×4 @RIR2-1 (Dec 10: 60×5 ×4; pre-trip best 77.5×8 Nov 4); seated leg curl 63.5×11/11/8 (3 of 4 sets; ≈ Dec 10); leg extension 80×10/10/8 (≈ 77.5×12/12/10); Bulgarian 22.5 kg total ×12 ×2 (first since Sep 20, 32×12 at BF); stiff-leg slot replaced by the TTL lying leg curl 32×18, 46×8 (saved under the stiff-leg in the app: no swap existed → tracker v2.9 + CSV relabel to "Leg curl allongé"); shrug and ab bench not done (2nd Lower B v3 in a row without shrugs). First full home-scale 7-day average (Dec 9-15): 70.7 kg / 79.0 cm (pre-trip Nov 9-15: 71.7 / 79.4). Dec 14 eaten 3,964 vs target 3,410; Dec 15 71.0 kg / 79.4 cm the morning after.
Dec 15: Dec 14 intake 3,964 = Christmas dinner with friends at a Peruvian restaurant (ceviche, one beer, rice, fries and beef, riz au lait), an estimate. Dec 15 weigh-in (71.0 / 79.4) is the morning after. Yannick: felt clearly better in Lower B than the week before; watch the hack squat over the next TTL sessions (January; Basic Fit hack over Christmas is a different machine). Dec 15 Lower B merged (14 sets), the 2 stiff-leg-slot sets relabelled "Leg curl allongé". Tracker v2.9 pushed and verified live.
Dec 15: Week plan (Yannick): Upper C v3 at TTL on Fri Dec 18 (first Upper C v3, arms at 2 sets), drive south Sat Dec 19, alone and free to train Sun Dec 20. Claude's advice: Sun = Upper A v3 at Basic Fit (starts the next week one day early, the app's next up); if the back or shoulders are still sore from Friday after the drive, do Lower B first instead. At Basic Fit the app shows local BF references first for dumbbells (Sep-Oct) with the newer TTL session as the "elsewhere" line; machine numbers come from other BF clubs (rough guide only).
Dec 15: Upper C v3 opener changed (Yannick; what he had in mind since the v3 design): Iso-Lateral Row → Iso-Lateral Front Lat Pulldown at TTL (history continues, Nov 9 35/arm ×12/10), close neutral-grip lat pulldown at Basic Fit (new history), 3×8-12. Lats now trained twice a week (vertical pulls 8 sets), wide rows stay in Upper A. Tracker v2.10 built (sw cache v20; 48 checks pass, real-export roundtrip 81 workouts unchanged), not live until Yannick pushes. Also clarified: "cable lateral raise" = "Élévations latérales poulie" (app shows English names, exports French).
Dec 15: Tracker v2.10 pushed and verified live (commit fe65542, sw cache v20).
Dec 16: Upper B v3 at TTL merged (23 rows; export Dec 16). Every lift up on Dec 11: Smith press 20 × 11/10/8 (was 7/7/6), cable lateral 3.75 × 13/12/10/10 (was 2.5 × 17/17/15/15; 4 of 5 sets both sessions), rear-delt machine 47 × 12/12 + cable fly 3.75 × 15/12, incline curl 12.5 × 11/9/8, HS triceps 53 × 9/7/6, preacher 12.5 × 14/10/9, rope 35 × 12/12/10 (was 30). Against Nov 10 (pre-trip): incline curls back level, HS triceps about one rep short, rear-delt machine still lighter (56.5 → 47). Rear-delt machine target fixed in the CSV 4×12-15 → 2×12-15: a phone placeholder from before the cable-fly split kept 4 rows (placeholders keep their set count until the session is saved; cleared now, next Upper B opens 2 + 2; Upper C/Upper A placeholders match v2.10). Health: Dec 15 intake 3,268 vs WADP target 3,278 (on target); Dec 16 morning 71.0 kg / 79.5 cm (jump from 69.9 after the Dec 14 restaurant dinner); 7-day average 70.7 kg / 79.0 cm, flat at maintenance.
Dec 16: Idea for later in 2027 (Yannick, thinking out loud, not decided): train every other day (1 on / 1 off, any weekday) instead of A-LB-B-rest-C-rest-rest. Claude's recommendation: keep the v3 sessions as an 8-day rotation (Upper A · off · Lower B · off · Upper B · off · Upper C · off). No app or dashboard change needed (the app opens the next session in sequence; dashboard cycles follow the session sequence). Trade-off: 3.5 sessions/week, ~12% less weekly volume; add +1 set on 2-3 priority exercises only if progress stalls. To revisit at a post-Christmas review.
Dec 17: Health data checked (501 rows, no duplicate dates). Dec 16 intake 3,300 vs WADP target 3,290 (on target, 13k steps). Dec 17 morning 71.0 kg / 79.4 cm, sleep 6 h 53. 7-day average 70.7 kg / 79.0 cm, flat. Dec 10-16 logged balance +171/day on average (Dec 12-14 over, incl. the restaurant), yet weight flat: intake estimates are rough while eating out.
Dec 17: Yannick: diet not optimal (eating out, half a pinsa Dec 16; protein reached daily); feels he looks flat ('definition but no volume') and liked his look more during the trip. Data: end-of-trip waist 77.8-78.8 cm (Nov 30-Dec 5) vs 79.0-79.6 now at a similar weight, likely food volume/bloating (restaurant, wheat) rather than fat. Plan (Yannick): before the bulk starts, take body measurements he can do alone (arms, thighs); chest/shoulders via standardised photos. Measurements go in a separate file (not new health_data.csv columns); Claude to set it up when he's ready.
Dec 18: Upper C v3 at TTL merged (20 rows; export Dec 18), first Upper C v3; cycle 19 complete (Mon Upper A, Tue Lower B, Wed Upper B, Fri Upper C). Front lat pulldown 35/arm × 11/10/9 (Nov 9: 12/10, back to pre-trip), incline DB press 22.5 × 8/8/7 (pre-trip 25 × 8/7, still −2.5/DB), cable lateral 3.75 × 14/12/11. New baselines: face pulls 42.5 × 10 (30 × 18 too light; try ~37.5 for 12-15), upright row 35 × 12, overhead rope 30 × 12, incline curl 12.5 × 11/9, hammer 10 × 10, wrist curl on the cable 30 × 12. 20 of 23 sets (face pulls, upright row, hammer one short). Wrist curls were on the cable but saved as dumbbell (35/30 kg/DB): CSV relabelled "Wrist curl poulie"; tracker v2.11 built (cable wrist curl at TTL, display fix for Dec 18; sw cache v21; 48 checks pass + real-export roundtrip, 83 workouts unchanged), not live until Yannick pushes. Health: Dec 17 intake 2,793 vs target 2,706; Dec 18 morning 70.3 kg / 78.8 cm; 7-day average 70.6 kg / 79.0 cm.
Dec 20: Upper A v3 at Basic Fit (south, day after the drive) merged (18 rows; export Dec 20); cycle 20 started. Free weights up on Dec 14 (TTL): dips +10 × 8/8/7 (was 8/7/7), bench 60 × 6/5 then 50 × 8 (was 60 × 5/5/5). Machines vs BF Sep-Oct (machines may differ): pulldown 66 × 9/8/7 (= Sep 19), pec fly 59 × 15 (1 of 2 sets), wide-grip seated row 45 × 13 working (52 × 7 vs Oct 59 × 12, new baseline), single-arm pulldown 54 × 6 then 45 × 8. Cable lateral BF 4.5 × 20, 6.8 × 10/10; Yannick's note "divide by two" (likely a 2:1 pulley): advice = log the stack reading as shown (BF cable has its own history), stay at 6.8 and build to 12-15. Health: Dec 18 intake 3,246 vs 3,135, Dec 19 (drive, Move 397) 2,668 vs 2,397; Dec 20 morning 70.7 kg / 78.8 cm, sleep 8 h 20; 7-day average 70.7 / 79.0, flat. Tracker v2.11 still not pushed (needed before the next Upper C at BF).
