# START HERE — Live State

**Last updated: Dec 6 2026.** (Trip Nov 16–Dec 5 done; its daily data and sessions are NOT entered yet —
next long session: data update + imputation of missing variables.)
This file is a living snapshot — edit it in place as things change. Don't let it grow into a log;
that's what `07_recent_session_log.md` is for.

## Who Yannick is (quick)

34y male, 185cm, born 1992, lives in Alsace (Saint-Louis/Basel area), works an office job with a
~30min bike commute each way. Wife Mounia; first baby Malya born Dec 23 2025 (newborn sleep
constraint is permanent context — see `04_profile_goals_and_style.md`).

## Body, right now

- **Latest measurement (Oct 12): 72.0 kg and 79.5 cm waist** — the same for the third morning in
  a row (Oct 10–12): 0.4 below the Oct 7–9 plateau at 72.4 and at the waist low (previous low
  79.6), first days at the 100 target, still too early to call a trend. Oct 6's first fresh post-Budapest
  reading was 73.0 kg / 81.0 cm; Oct 3–5 repeat Oct 2 because Yannick did not measure during the
  trip. The Oct 7–8 reversal puts measurements close to Oct 2 (72.2 kg / 79.6 cm), so treat Oct 6
  as a travel-related fluctuation, not a new trend or fat-gain signal.

- **Body fat estimate (Oct 14): about 13%** (range 12–13.5). Formulas on the Oct 10–14 averages
  (72.1 kg, 79.6 cm): RFM 17.5, Deurenberg 16.9, YMCA 11.7 (mean 15.4 — overstates for a lifter);
  anchored to the July 5 US Navy reading (~14%) they give ~11.3–13.4, centre ~12. Yannick's visual
  self-check (upper abs relaxed, centre line, lower abs) says 13–14%, closer to 13, some days ~12.
  Working number 13%; goal (4 abs visible in normal light) ≈ 12%, ~0.7 kg of fat away. Add a neck
  measurement to run US Navy again; compare monthly photos in the same light.

## Nutrition — WADP deficit: currently **0 = maintenance** (Dec 9 2026, until after Christmas; was 200 from Oct 22)

Full protocol in `01_nutrition_wadp.md`. Quick state:
- **Dec 9 decision (Yannick): maintenance until after Christmas** (back from the trip, can't track
  intake for now; tracking resumes in a few days or after Christmas). Deficit 0 (dashboard constant
  `CURRENT_DEFICIT_KCAL` = 0). While untracked: eat normally and watch home-scale weight (7-day
  average from Dec 9; trip weights were other scales) and waist. The Dec 6 "Deficit 100 for 1 week"
  step is replaced by this maintenance block (a 100 kcal week over Christmas is below meal noise).
  **When to start the bulk is decided together at a weekly review after Christmas** (not an app
  rule). Claude's input for that review (Dec 9): no cut by default; check home-scale waist
  (14-day average vs ~79.4 before the trip): ≤ ~80.5 → start the +100 bulk after 1-2 tracked weeks at
  Deficit 0; ≥ ~81 (holidays added fat) → 2 weeks at Deficit 200 first, then the same ramp.
- **Dec 6 decision (Yannick): very conservative bulk, ramped in from just before / just after
  Christmas.** The January recomp-cut is dropped. His ramp, in the WADP formula `2,000 + Move −
  Deficit`: Deficit 100 for 1 week → Deficit 0 for 1-2 weeks (length decided on the 7-day weight
  average, not single weigh-ins: Christmas meals spike water) → surplus 100 (intake `2,000 + Move +
  100`) for as long as lifts keep improving and weight trends up. Judge the weight trend over 3-4
  weeks: +100 kcal is ~0.05-0.10 kg/week, below week-to-week noise. Guards kept from the WADP bulk
  rules: waist 14-day average must not rise in the first weeks; stop at waist +2 cm or weight +3-4
  kg. The old B2 step (+150-200) is not planned; any step above +100 is decided together. **Weekly
  reviews done together for the whole bulk.** Trigger (waist 14-day average ≤ 80 cm) was met in
  November (79.0-79.5); re-check once the trip data (Nov 16–Dec 5) is entered.
- **Oct 9 decision (Yannick): Deficit 200 → 100.** He has been deliberately targeting 100 since
  coming back from Budapest (Oct 5–8 completed deficits averaged 109). Rationale: 200 has run
  since Sep 13/14; he still wants belly fat to keep coming off but now wants to give muscle gain
  more room, and the full-history review shows strength still progressing. This is the planned
  slow ramp (200 → 100 → 0 → small surplus). **Judge its impact at the weekly review on Sunday
  Oct 11 / Monday Oct 12:** waist 7- and 14-day averages (still drifting down or flat is fine),
  weight trend and main-lift strength. The prior week (Sep 28–Oct 4) is Budapest-affected, so also
  compare against the clean Sep 14–27 weeks. Dashboard constant `CURRENT_DEFICIT_KCAL` set to 100.
- Ramped down from 300→200 starting Sep 13/14 (cut had hit diminishing returns on waist, and the
  goal-2 tradeoff — "look like a lifter" vs "getting skinnier" — started biting visibly).
- Held at 200 for two weeks; Sep 24 Yannick considered stepping to 100 (visual "skinny" concern +
  soft lower-belly observation) but **explicitly decided to stay at 200**, reassured that strength
  still PR'ing = muscle is being protected, and that some of the "flat" look is just glycogen
  depletion (reversible), not tissue loss.
- **The planned Sunday Sep 27 review was run late on Sep 28 but was inconclusive because of travel
  data.** Sep 21-27 nominal WADP deficit averaged only ~5 kcal/day due to a one-off 4,000 kcal
  intake day on Sep 26 (the other six days averaged ~163 kcal/day deficit). Waist improved versus
  the prior week, but weight was carried forward from Sep 24 onward and waist was carried forward
  for Sep 27-28. Decision: temporarily hold Deficit=200 and reassess 200-vs-100 once fresh
  post-travel measurements resume Sep 29; do not treat carried-forward values as observations.
- Sep 28–Oct 1 completed at nominal WADP deficits of 185, 158, 173, and 268 kcal/day (mean 196).
  Budapest entries show nominal balances of +50 kcal deficit Oct 2, −816 Oct 3, and −112 Oct 4
  (mean nominal surplus ~293 kcal/day across those three days), but the calorie intakes were
  Yannick's rough personal estimates. Treat these balances as directional only, not precise
  measurements. The full Sep 28–Oct 4 WADP average is −13 kcal/day across 7 days versus +5 the
  prior week; excluding the three travel days, Sep 28–Oct 1 averaged a 196 kcal/day deficit.
  Weight 7dMA was 72.37 kg (+0.30); waist 7dMA 79.74 cm (−0.06) and 14dMA 79.77 cm (−0.24).
  Five sessions vs four prior, average sleep 6.65h. These travel-affected figures do not support a
  deficit change. Oct 5 closed at a logged nominal 186 kcal deficit. Hold Deficit=200; do not
  compensate for trip food/alcohol.
- **Oct 8 daily review:** Oct 7 completed at Move 1,126 and intake 2,997, a nominal WADP
  deficit of 129 kcal. Oct 5–7 completed deficits were 186, 68 and 129 (mean 128 kcal/day).
  Oct 8's fresh waist reading is back at 79.6 cm; keep Deficit=200, without compensating for
  travel or treating one morning as a new trend.
- **Oct 9 daily review:** Oct 8 completed at Move 714 and intake 2,660, a nominal WADP deficit of
  54 kcal. Oct 5–8 completed deficits were 186, 68, 129 and 54 (mean 109 kcal/day), below the
  200 setting but matching the 100 Yannick was already targeting (formalised the same day, see
  above). Weight and waist are stable. Oct 9 completed (Move 1,223, intake 3,092) at a nominal 131 kcal
  deficit; Oct 5–9 mean 114 kcal/day, at the 100 target. (Oct 9's Move was first entered as 3,112,
  the Apple total, and corrected by Yannick the next morning.) Oct 10 completed (Move 1,194,
  intake 3,084) at a nominal 110 kcal deficit; Oct 5–10 mean 113 kcal/day (six completed days:
  186, 68, 129, 54, 131, 110), at the 100 target. Oct 11 completed (Move 1,389, intake 3,204) at a nominal 185
  kcal deficit, so Oct 5–11 (the full Mon–Sun week) averaged 123 kcal/day.
- **Weekly review Oct 5–11 (first week at 100), run Oct 12: HOLD Deficit=100.** Nominal deficit
  123 (target 100; days 186/68/129/54/131/110/185), intake 2,975, Move 1,098, steps 8.9k, sleep
  7.7 h. Weight MA7 72.34 (prior 72.37) and waist MA7 79.83 (+0.09) / MA14 79.79 (+0.02) look flat
  but are distorted: Oct 3–5 repeat Oct 2 (no measuring in Budapest) and Oct 6 was a 73.0 / 81.0
  post-trip outlier. The fresh readings since Oct 7 are the lowest logged: weight 72.4, 72.4, 72.4,
  72.0, 72.0, 72.0 and waist 79.8, 79.6, 79.8, 79.5, 79.5, 79.5; excluding Oct 6 the week's waist
  mean is ~79.63 versus 79.74 the week before. Strength: cycle 12 complete, 14 lifts up (3 PRs), 5
  flat, 5 down (the downs are mostly non-comparable: preacher convention, kneeling-curl test
  baseline, first squat on the TTL rack), 93 hard sets (+5), 5 sessions. Plan: hold 100 for at
  least two clean weeks (Oct 12–25), then decide Oct 26 whether waist/strength allow the step to
  0; do not step on this week's noisy data. Aim intake closer to the target (2,000 + Move − 100).
- Rule to apply: if waist keeps drifting down at 200 → hold. If it's genuinely stalled → step to
  100. Don't jump straight to 0/surplus — he's deliberately doing a slow ramp (200→100→0→small
  surplus) to avoid a past mistake of overshooting into fat gain during the bulk transition.

## Training — YF-UL5 in tracker app v2 (venue-aware, since Oct 9)

Full program in `02_training_program.md`. Quick state:
- **Program v3 (4 sessions), all four validated Dec 8, built in tracker v2.5 Dec 8** (default
  program; v2's five sessions stay selectable; first v3 session Wed Dec 9 = Upper A): week = Upper A
  → Lower B → Upper B → rest → Upper C → rest → rest (Yannick, Dec 8), Lower A removed, cable
  lateral raises 3×/week, more delt/arm sets, rest capped at 2:00. Full text in `02_training_program.md`.
  **No planned 6-8 week cycles (Dec 6 decision):** 16 weeks without a deload kept a steady 40-55%
  weekly PR share, so v3 runs open-ended and changes only when the data shows a stall. Stall rule:
  an exercise's best set (e1RM) doesn't improve for 3 exposures in a row at the same gym (ignore v3
  weeks 1-4, new baselines inflate PRs). 3 exposures is a watch flag in the weekly review, not an
  automatic action: Yannick thinks 3 weeks may be too short, so the threshold (4-5?) gets
  calibrated on the first v3 data. Response ladder: check context (sleep, travel, illness,
  low-intake days) → change that exercise (add a set, shift the rep range, rotate the variant) →
  several stalls at once or weekly PR share < 30% two weeks running → one easy week (half sets,
  same loads) → still flat after it → change the program.
- **Oct 20 `Upper B` (TTL) merged — cycle 14, 3/5** (Lower B Oct 18, Upper C Oct 19, Upper B Oct 20):
  OHP 40×6/5/4 @1/0/0; HS shoulder press 17.5×12/11/9 (per arm, all sets at one load); Flame Sport
  2.5×12/10/10 + 0×16; rear-delt machine 54×12/11; incline curl 12.5×10/10/9/9; HS triceps
  extension 51×11/9/9 (+2.5 kg vs Oct 14); preacher 12.5×13/10/9 (Oct 14: 12/8/7); rope pushdown
  43×12/10/10/10 (Oct 14: 10/9/8/8). Cable reverse curl not logged.
- **Plan for Oct 20–25 (Yannick, Oct 20): a clean week, all seven days on the 100 dial, no
  flexible days.** The Oct 19–25 weekly review should read it as a full-adherence week; the "5+2"
  flexible-day structure is still undecided and would start the week after.
- **Back squat preference (Yannick, Oct 24):** he gets mild back soreness the day after back
  squatting (he could still play an hour of basketball), so at TTL he prefers the programmed
  **belt squat** and RDL over the barbell squat. This is only a light reminder for the chat. No
  app or program change: on the Asia trip he will do whatever Lower A options are available.
- **Oct 27 `Lower B` (TTL) merged — cycle 15, 2/5** (Upper C Oct 26, Lower B Oct 27): ab bench 15×12,
  20×9, 20×8; hack squat 75×9/9/8 @2 then 80×3 @0 (Oct 18: 70×8×3 + 80×3); seated leg curl 73×8,
  10, 9 (up 2.5 kg from 70.5×12); leg extension 84.5×12/10/10 (Oct 18: 11/9/8).
- **Oct 28 daily review:** Oct 27 completed at Move 1,003, intake 2,857, nominal deficit 146 (target at
  200 was 2,803). Oct 28 morning 72.1 kg, waist 79.4, sleep 7h50. Lower B (Oct 27) was exported on the
  morning of Oct 28 and merged.
- **Oct 27 daily review:** Oct 26 (poor-sleep day, Upper C) completed at Move 1,022, intake 2,936,
  nominal deficit 86 (target at the 100 end was 2,922, at 200 was 2,822). Oct 27 morning 72.1 kg
  (+0.4 vs the 71.7 low), waist 79.4, sleep 8h33. No new export (Lower B today).
- **Oct 26 `Upper C` (TTL) merged — opens cycle 15 (1/5)**: Iso-Lateral Row 42.5×12 ×2 (+ a barbell
  bent row with +20 kg, 12 and 13 reps @2, only in the note); Front Lat Pulldown 35×10 ×3 (top of
  range); incline DB press 25×9/8/7; DB fly 20×10/9; pec fly machine 40×12/11; cable pullover
  50×12 ×2 (was 44×14 then 50×9). Lateral raise/face pull finisher skipped (Upper B is Oct 28).
- **Nov 13 daily review:** Nov 12 (rest day) completed at Move 674, intake 2,600, nominal **+74** (target at 200 was
  2,474, so 126 over; Apple −31), exactly what the Move regression predicts for a rest day (2,667). Nov 9–12
  average nominal +236, on the 200 dial. Nov 13 morning **71.6 kg / 79.4 cm / 6h00** (short night). No new export.
- **Nov 12 daily review:** Nov 11 (Lower B day) completed at Move 884, intake 2,585, nominal **+299** (target at 200
  was 2,684, so 99 under; Apple +201). Nov 9–11 average nominal +289, a bit deeper than the 200 dial but under
  the −400 cap. Nov 12 morning **71.6 kg / 79.5 cm / 8h18** (weight flat, waist +0.5 vs 79.0, within its normal
  ±0.5 noise). Today is a rest day (target ≈ 2,000 + Move − 200, ~2,250 fixed if Move is low); no new export
  (Lower B was already merged on Nov 11).
- **Nov 11 `Lower B` (TTL) merged — cycle 17 at 3/5** (12 sets, backup made): hack squat back at 75 kg
  8/8/8/5 @2/1/1/2 (29 reps, same as the Oct 27 best; e1RM 95 vs 98 only because the top set is lighter than
  77.5×8); seated curl 73×12/11/11 (PR, e1RM 102.2); leg extension 89×10/9/8 (+2.5 kg, flat e1RM); ab bench
  crunch 20×12/12 (2 sets), no jackknife or leg raise. Week Nov 9–15 so far: 47 hard sets, 8 PR / 3 up / 6
  flat / 1 down; quads 7, hamstrings 3, abs 2. Remaining this cycle: Upper A (Fri Nov 13), Lower A (Sat Nov 14).
- **Nov 11 daily review:** Nov 10 (Upper B day) completed at Move 1,145, intake 2,803, nominal **+342** (target at
  200 was 2,945, so 142 under; Apple +260), above the 200 dial but below the −400 cap; Nov 9–10 average
  nominal +285. Nov 11 morning **71.6 kg / 79.0 cm / 7h20**: back at the Nov 4–6 clean baseline (71.5 / 79.0)
  a day earlier than expected, so the sugar weekend is fully unwound.
- **Nov 10 `Upper B` (TTL) merged — cycle 17 at 2/5** (20 sets, backup made; message said "Upper C" but the file was Upper B):
  OHP 40×5/4 @0 + 30×10 back-off (same top sets as Nov 3); shoulder press machine 20×9/8 (2 sets); Flame Sport
  2.5×13/12/12 + 1.25×12; rear delt 56.5×12/10 (flat); incline curl **15×8 @0** (PR) then 12.5×10/9; HS
  triceps ext 53×10/9 (up, was down on Nov 3); preacher 13.75×12 (1 set only); rope pushdown **50×10 ×3**
  (PR, +4 kg). Reverse curl not done (also skipped Nov 3). Shoulders flat vs a week ago, arms moved. Week
  Nov 9–15 so far: 35 hard sets, 7 PR / 3 up / 5 flat.
- **Nov 10 daily review:** Nov 9 (Upper C day) completed at Move 1,325, intake 3,098, nominal **+227** (target at
  200 was 3,125, so 27 under; Apple +153), right on the dial after the sugar weekend. Nov 10 morning
  **72.0 kg / 79.5 cm / 6h19**: water unwinding (−0.4 kg, −0.3 cm vs Nov 9) but not yet back to the Nov 4–6
  clean baseline (71.5 / 79.0); expect that by ~Nov 12. No new tracker export (Upper B planned today).
- **Weekly review Nov 2–8 (run Nov 9), with interpolated gaps.** Nov 5–8 intake was not tracked and weight
  was not measured Nov 5–8 (CSV values of 71.5 are carried forward); waist was measured. Estimates (kept out of
  the CSV): weight linear Nov 4 71.5 → Nov 9 72.4; Thu Nov 5 ("ok") intake from a regression on Move over
  Sep 14–Nov 4 (n=52: intake = 2,121 + 0.81×Move, SD 244, so intake follows Move only ~80%) = 2,902;
  Yannick's detail: **Fri Nov 6 and Sat Nov 7 were the big sugar days, Sun Nov 8 less, Thu ok** → Fri/Sat at
  2,000 + Move + X, Sun at 2,000 + Move + Y. Scenarios (X, Y): lower (600, 200), **central (1,000, 400)**,
  high (1,500, 700). Observed days: Nov 2 −145, Nov 3 +389, Nov 4 +240 (nominal). Week nominal deficit per
  day: −122 / **−265** / −450 (Apple −243 / −385 / −571); week total −853 / **−1,853** / −3,153; central
  intake 3,079, ≈ +0.2 kg fat at most (the rest of the scale/waist change is water/glycogen). Move 814,
  steps 9.4k, sleep 6h57 avg. Two-week nominal (Oct 26–Nov 8, central) ≈ −100 per day, near maintenance.
  Body: MA7 weight 71.91 (interp; prev 72.04), MA7 waist 79.47 (prev 79.37); clean days Nov 4–6 waist
  78.9 / 79.0 / 79.0 (all-time lows), then 79.5 / 80.0 after the sugar days, Nov 9 morning **72.4 kg /
  79.8 cm / 7h** (+0.9 kg vs Nov 4, water-dominated as on Nov 3). Training: 4 sessions (Upper C, Upper B,
  Lower B, Upper A), 61 hard sets (prior 70), 10 PR / 4 up / 6 flat / 3 down; bench 70×5 (PR, +2.5 kg),
  dips +15×7, T-bar row 25×12; Upper A was short (11 sets: no shrug/lateral/face pull). Back 15, chest 12,
  quads 7, hamstrings 3, abs 4, glutes 0. Nov 9 Upper C (cycle 17 at 1/5): 5 PR / 2 flat after the weekend
  (pulldown 35×12, row 45×10/9, T-bar 27.5×10, pec fly 42.5, DB fly 20×12). Verdict: planned weekend, no
  compensation; run the clean-day dial 100–200 (use 200) through Nov 15, maintenance from Nov 16. Rest days
  leak (natural intake ~2,400 at Move ~350 vs target ~2,150): suggest ~2,250 as a fixed rest-day target.
- **Schedule update (Yannick, Nov 4): he is in Thailand/Malaysia from Nov 16, not Nov 8** (Nov 8-15: he will try a
  normal 5-session cycle at home, TTL), and **training 5 times a week may be hard from now on** (expect 3-4 sessions a week;
  cycles will take longer than a week). The deficit end date (was ~Nov 7, "maintenance for Thailand")
  is therefore open: proposed 100-200 by feel until ~Nov 15, then maintenance (~2,000 + Move) from
  Nov 16, earlier if waist reaches ~78.5. Not confirmed by Yannick yet. Hotel/other gyms from Nov 16.
  Update Nov 9: Yannick did **Upper C on Mon Nov 9** (not Lower A), so cycle 16 closed 4/5 (Lower A missing
  for the 3rd cycle, last done Oct 23) and cycle 17 is open at 1/5. Plan from Yannick (Nov 13, replaces the Nov 9 one): Fri Nov 13 rest,
  **Sat Nov 14 Upper A, Sun Nov 15 Lower A** (closes cycle 17 at 5/5), Mon Nov 16 travel day, then holiday
  in Thailand/Malaysia where training may change a bit but he will still train. Weekly review Nov 15/16.
- **Nov 4 `Lower B` (TTL) merged — cycle 16 at 3/5** (Upper A and Lower A still missing; Thailand from Nov 8).
  **Plan (Yannick, Nov 4): Upper A Thu Nov 5, probably no Lower A this cycle (it would close 4/5, Lower A
  missing for the third cycle: 13, 15, 16), Fri-Sun Nov 6-8 rest days.**: 14 sets. Hack squat 77.5×8/8/5/2 (up from
  75×9/9/8 + 80×3; e1RM 98.2 vs 97.5, but sets 3-4 dropped off, so 77.5 is not yet a 3-set load);
  seated leg curl 73×11/9/9 (PR, 98 → 99.8 e1RM); leg extension 86.5×11/10/8 (+2 kg, flat e1RM);
  weighted jackknife 40×7/9/6 (+1 rep total vs Oct 23); ab bench crunch only **one** set (20×12; program is 4) and no leg
  raise, confirmed by Yannick as what he did. Week so far 50 hard sets, 7 PR / 3 up / 5 flat / 3 down; quads 7,
  hamstrings 3, abs 4. Next time at TTL: hack squat back to 75 for 3 clean sets before 77.5.
- **Nov 4 daily review:** Nov 3 (Upper B day) completed at Move 1,008, intake 2,619, nominal **389** (target
  at 200 was 2,808, so 189 under; Apple 308), a rebound after the Nov 2 surplus. Nov 2–3 two-day average:
  nominal 122, Apple 36, i.e. on the 100–200 plan. Nov 4 morning **71.5 kg / 78.9 cm / 8h09**: the
  Nov 3 water bump (72.5 / 80.5 after rice noodles, stress and 5h05) fully unwound; 71.5 is the lowest
  weight since Jan 6 2026 (it was 70-71.5 in autumn 2025) and 78.9 the lowest waist ever recorded (waist
  tracking started May 24 2026, 163 readings). MA7 weight 72.00 (prior
  72.04), waist 79.47 (79.37), MA14 72.01 / 79.44. Single-day 389 is below the −400 hard cap but at the
  top of what a day should be; do not repeat it after a poor night. Sleep row logged (wake/pee not stated).
- **Nov 3 daily review + sessions merged (cycle 16 at 2/5):** Nov 2 (Upper C day, stressful day, rice
  noodles estimated not weighed) completed at Move 1,185, intake 3,330 (later corrected from 3,285), nominal **−145** (target at 200
  was 2,985, so +345 over target; Apple −235). Nov 3 morning **72.5 kg / 80.5 cm / 5h05** (+0.9 kg,
  +1.1 cm vs Nov 2): read as carbs/sodium water plus stress and a short night, not fat (a −145 day is
  ~0.02 kg of fat); weight is back to its Oct 19–20 level, waist 80.5 is the highest reading since
  Oct 6. Expect it to unwind over 2–4 days; do not compensate. Nov 2 `Upper C` (TTL): row 42.5×12 /
  45×8, pulldown 35×11/10, incline DB 25×8/8/6, DB fly 20×10 ×2, pec fly 40×12 ×2, pullover 56×10/8
  (PR), T-bar row 20×12 / 22.5×12 / 25×10 (first full logged T-bar sets). Nov 3 `Upper B` (TTL, early
  morning after 5h05, 20 sets, shorter than Oct 28's 26): OHP 40×5/4, shoulder press machine 20×9/8/8
  (PR), Flame Sport 2.5×12 ×3, rear delt 56.5×12/10 (PR), incline curl 12.5×12/11/10, HS triceps ext
  53×9 ×2 (down vs 72 e1RM), preacher 13.75×11/9, rope pushdown 46×12 ×3 (PR). Week so far: 36 hard
  sets, 5 PR / 2 up / 4 flat / 3 down. Lower B and Lower A not done yet this cycle.
- **Tracker v2.4 prepared (Nov 3, not pushed by me): optional T-bar row also in TTL Upper A**, after the
  close-grip row (3×10-12, RIR 1-2, 2:00; TTL only; same gear as Upper C so "last time" is shared).
  `sw.js` cache bumped to `yf-tracker-v14`; `node checks.cjs` passes (38 checks, T-bar check extended
  to cover Upper A and the non-TTL/other-session negatives). Yannick commits and pushes; then reload
  the app twice (update banner) to get it.
- **T-bar row history added to the CSV (Nov 3, backup made):** Oct 9 15×12 (RIR blank) and Oct 26 20×12 /
  20×13 @RIR2 were copied from the Iso-Lateral Row notes (same TTL chest-supported machine, total-plate
  convention assumed). The Oct 30 set at 15 kg has no reps, so it stays in the note only. Counts for the
  Oct 26 week go from 68 to 70 hard sets. Yannick wants to use the T-bar row more (traps/upper back).
- **Weekly review Oct 26–Nov 1, run Nov 2: hold Deficit=200 to ~Nov 7.** Nominal deficit 66 (Apple −46):
  86, 146, 171, 229, **−456** (Oct 30, intake re-estimated at 3,600 after a dinner at a friend's), 145,
  142; excluding Oct 30 the six other days average 153, right on the 200/150 plan. Intake 2,855, Move
  921, steps 8.6k, sleep avg 6.9 h (Oct 26 5h53, Oct 30 5h57, Oct 31 6h09). Weight MA7 72.04
  (prior 72.27), waist MA7 79.37 (79.54), MA14 79.46 (79.56): slow decline continues; fresh readings
  weight 71.6–72.1 and waist 79.2–79.5 (Nov 2 morning 71.6 kg / 79.4 cm / 7h45). Training: 4 sessions
  (Upper C, Lower B, Upper B, Upper A), 68 hard sets, 6 PRs (incline curl, hack squat, pullover,
  pulldown, triceps extension, Flame Sport lateral), 13 up/4 flat/5 down (downs mostly load
  increases or the seated OHP sets); quads 7, hamstrings 3, glutes 0, abs 3 hard sets (legs low
  because Lower A skipped). Plan: keep 200 through Nov 7, then maintenance in Thailand (intake ≈
  2,000 + Move).
- **Cycle 15 closed 4/5 (Oct 26–30): Yannick skipped Lower A (Oct 31).** Cycle 16 starts with Mon Nov 2
  Upper C if the day goes well; tentative: Tue Lower B, Wed Upper B, Thu Upper A (depends on how the
  week goes; the coming weeks before/around the Thailand trip may be hard for training). Weekly
  review Oct 26–Nov 1 on Nov 2. The flat weight (72.1 for ~5 days) is explained by heavy dinners
  out on Thu Oct 29/Fri Oct 30 (meat and potatoes). Lower A has now been the missing session in
  cycles 13 and 15.
- **Nov 1 daily review:** Oct 30 (Upper A day) completed at Move 1,144, intake 3,088, nominal 56 (target at
  200 was 2,944); Oct 31 at Move 685, intake 2,540, nominal 145 (target 2,485). Oct 26–31 average
  nominal ~139 on the 200 dial. Nov 1 morning 72.1 kg, waist 79.5, sleep 7h27 (Oct 31 night 6h09).
  Lower A (planned Oct 31) has not been exported, so cycle 15 stays at 4/5. Weekly review of
  Oct 26–Nov 1 planned for Nov 2; last week at home before Thailand is Nov 2–7.
- **Oct 30 daily review:** Oct 29 (rest day, dinner at a friend's house, intake an estimate of 2,500)
  completed at Move 729, nominal deficit 229 (target at 200 was 2,529). Oct 30 morning 72.1 kg, waist
  79.4, sleep 5h57 (short nights this week: Oct 26 5h53, Oct 29 6h46, Oct 30 5h57).
- **Oct 30 `Upper A` (TTL) merged — cycle 15, 4/5** (only Lower A left): pulldown 70×12/10/10; row
  65×9 then 62.5×12/11; bench **67.5×5 ×4** (up from 65); single-arm pulldown 56×12/9 (note: one
  extra set of a chest-supported bent row at 15 kg); dips +15×6/5/5. Finisher not logged.
- **Oct 29 daily review:** Oct 28 completed at Move 1,253, intake 3,082, nominal deficit 171 (target at 200
  was 3,053). Oct 26–28 average nominal deficit 134. Oct 29 morning 72.1 kg, waist 79.2 (new waist
  low), sleep 6h46. Rest day today; cycle 15 at 3/5 (Upper A, Lower A to do).
- **Oct 28 `Upper B` (TTL) merged — cycle 15, 3/5** (Upper C Oct 26, Lower B Oct 27, Upper B Oct 28): OHP
  40×4 @0, 4 @1, 2 @0 (first and last set done seated); HS shoulder press 17.5×12/12/9; Flame Sport
  lateral 2.5×13/12/11/9 (all four sets at 2.5); rear-delt machine 56.5×10/9 (+2.5 kg); incline
  curl 12.5×12/10/10/9; HS triceps extension 53×11/8/8 (+2 kg); preacher 12.5×12/11/9; rope pushdown
  43×13 then 46×10/9/10 (added a 2.5 kg plate — **reminder for the next Upper B: start the rope
  pushdown at ~46**). Reverse curl not logged.
- **Calibration approach (Oct 28, decided with Yannick):** keep WADP and the daily routine unchanged;
  use history to calibrate the deficit setting by chat analysis on request, roughly monthly, on the
  last ~6 weeks (precision ~±40 kcal). Gap between true maintenance (from weight trend + intake) and
  2,000 + Move: bulk ~+450, mini-cut ~+420, WADP era ~+70–90, last 8 weeks ~+30–60, latest 6 weeks
  +34 ± 36 (so a nominal 100 ≈ real ~135). It varies with intake level, so never reuse one global
  number (a future bulk must be re-calibrated in its first 4–6 weeks). Yannick estimates his
  logging error at ~1–5%; random error averages out, a consistent bias does not. He does NOT want a
  Streamlit Calibration tab. Cut analysis May 25–Oct 25: weight −3.2 kg and waist −5.2 cm while
  logged Apple/WADP deficits averaged −24/+37 per day (real ≈ 160).
- **Yannick's stance (Oct 26):** will target a deficit of 100–200 (200 on normal days, 100 on poor-sleep
  or hard-training days), performance stable or progressing, physique now lean, close to last
  year's cut look; wants to add muscle later with a properly managed bulk. Poor sleep Oct 25→26.
- **Weekly review Oct 19–25 (clean week, first 200 days), run Oct 26: keep the 200 dial to ~Nov 7.**
  Nominal deficit 81 for the week: 201, 92, 144, 135, 137 on the five training/normal days
  (average ~142, on the 200 dial), plus −69 (Oct 19, Greek dinner) and −70 on Oct 25, a day of
  nothing (Move 253, 2.3k steps, intake 2,323 vs a 2,053 target). Intake 2,842, Move 923, steps 7.2k.
  Weight MA7 72.27 (prior 72.21), waist MA7 79.54 (79.59), MA14 79.56 (79.71); fresh readings
  71.7 kg (lowest) and 79.3 cm (low) on Oct 25–26. Training: 4 sessions (cycle 14 closed 5/5 with
  Lower B on Oct 18), 72 hard sets, 7 PRs (back squat, dips, Glute Drive, lying curl, single-arm
  pulldown, triceps extension, DB fly), 12 up/5 flat/5 down (downs are load adjustments: close-grip
  row 62.5 vs 70, shoulder press 17.5 vs 20, etc.). Quads/hamstrings only 3 sets each this week
  (Lower B fell in the prior week); abs 6 sets. Sleep avg 7.7 h; Oct 26 morning 5h53.
- **Cycle 15 plan (Yannick, Oct 25):** Mon Oct 26 Upper C (opens cycle 15; cycle 14 closed 5/5 on
  Oct 23), Tue Lower B, Wed Upper B, Thu rest, Fri Oct 30 Upper A, Sat Oct 31 Lower A. Spacing
  checked: shoulders 2 days apart, chest/back and legs 4 days apart. Nov 2–7 is the last week at
  home (cycle 16 starts Nov 2); Thailand from Nov 8. Weekly review of the clean week planned Oct 26.
- **Oct 25 daily review:** Oct 24 completed (Move 1,252, intake 3,115, 13.1k steps) at a nominal
  deficit 137 (target at 200 was 3,052). Oct 25 morning 71.7 kg (lowest weight logged), waist 79.3
  (waist low), sleep 9h20. Days on the 200 dial (Oct 22–24) average ~139. Weekly review of the clean
  week (Oct 19–25) is due now/Monday.
- **Oct 24 daily review:** Oct 23 completed at Move 1,177, intake 3,042, nominal deficit 135 (target
  intake at 200 was 2,977). Oct 24 morning 72.2 kg, waist 79.6, sleep 6h23. Oct 22–23 average
  deficit ~140 on the 200 dial.
- **Oct 23 `Lower A` (TTL) merged — closes cycle 14 (5/5, all five sessions, 7 hard-day span
  Oct 18–23)**: back squat 85×5 @1, 85×5 @0, 85×2 @0 (Oct 10: 80×5/5/5 + 85×3); Glute Drive
  100×12, 110×12, 120×11 @0 (Oct 10: 80/90/100); lying curl 48.5×12/10/8 (was 46); ab bench
  12.5×12 ×3; weighted jackknife 40×8/8/5. No RDL or belt squat logged. Abs are back (6 sets).
- **Oct 23 daily review (first day of the 200 dial was Oct 22):** Oct 22 completed at Move 1,141,
  intake 2,997, nominal deficit 144 (target intake at 200 was 2,941). Oct 23 morning 72.2 kg, waist
  79.5, sleep 7h03. Clean-week days Oct 20–22 average a nominal deficit of ~146.
- **Oct 22 `Upper A` (TTL) merged — cycle 14, 4/5** (Lower B Oct 18, Upper C Oct 19, Upper B Oct 20,
  Upper A Oct 22; only Lower A left): pulldown 70×11/10/10; close-grip row 62.5×11/10/9 (was 70
  "too heavy"); bench 65×7/6/6/5 @1/2/1/0 (Oct 12: 6/5/5/4); single-arm pulldown 56×12/11 (was
  10/10); weighted dips +12.5×8/7 then +15×4 @0. Shrug/lateral/face-pull finisher not logged.
- **Decision Oct 22: Deficit back to 200 for the next 1–2 weeks (until ~Nov 7), then maintenance.**
  Clean days at intake = 2,000 + Move − 200, with 1–2 planned flexible days a week (weekly average
  ≈ −150); expected ~0.3–0.4 kg of fat and waist ~79.0–79.3. Reason: Yannick is bored of the
  deficit, wants abs (~12%) before the Thailand trip, and the 30-day data showed the waist moves
  only when the real deficit is ≥ ~150. From Nov 8 (Thailand; trip start moved to Nov 16 on Nov 4) plan is maintenance (~2,000 + Move,
  tracked loosely, waist-band guardrails ~78.5–80.5, weekly photo), Christmas the same, small
  recomp-cut in January. He will enter data on his Mac in Thailand; no travel mode in the Weekly
  Report. The dashboard constant `CURRENT_DEFICIT_KCAL` is set to 200 for this period.
- **Calendar constraint and goal (Yannick, Oct 22):** he is away in Thailand from Sun Nov 8 (moved to Nov 16 on Nov 4, Thailand/Malaysia) for about
  a month (training almost daily, weight tracking less accurate, waist still tracked), then
  Christmas. Goal: maintain body composition while getting stronger, stay around 12–13% body fat
  all year, and run a small recomp-cut again in January.
- **30-day trend check (Oct 22):** using only real readings (not carried-forward travel values),
  Sep 22–Oct 21: weight slope −0.03 kg/wk (flat), waist −0.08 cm/wk (79.88→79.64), nominal deficit
  only 39 (intake 3,000), versus Aug 22–Sep 20: weight +0.01 kg/wk, waist −0.22 cm/wk, nominal
  deficit 213. Strength accelerated (60% of lifts up vs 46%, median weekly change +2.6% vs +1.0%).
  Reading: slow fat loss is a result of the small realized deficit (recomp pattern), not a failure
  of the method; over the last 30 days energy balance ≈ maintenance (~3,000), so the real deficit
  ≈ the nominal one. Earlier "real deficit ~220 / maintenance ~3,200" came from endpoint averages
  distorted by carried-forward weights and is superseded. Reaching ~12% BF needs ~5,400 kcal of
  fat loss: ~8 weeks at a real 100/day, ~4–5 weeks at 150–200.
- **Oct 22 daily review (clean week, day 3):** Oct 21 (rest day) completed at Move 660, intake 2,568,
  nominal deficit 92 (target 2,560, on the dial); clean days Oct 20–21 average 146. Oct 22 morning
  72.2 kg and 79.4 cm (new waist low), sleep 8h18. No new export (cycle 14 still 3/5).
- **Oct 21 daily review (clean week, day 2):** Oct 20 completed (Move 1,147, intake 2,946, nominal
  deficit 201; target intake 3,047). Oct 21 morning 72.2 kg (back down from 72.7), waist 79.5, sleep
  7h08. The Oct 20 waist of 80.0 was noise.
- **Oct 20 daily review:** Oct 19 completed (Move 831, intake 2,900 per Yannick's restaurant estimate:
  Greek dinner ~1,200) at a nominal −69 (target intake 2,731). Oct 20 morning 72.7 kg (third morning
  at 72.7 after four higher-intake days), waist 80.0 (+0.5, treated as noise), sleep 7h11. Upper B
  planned today.
- **Oct 19 `Upper C` (TTL) merged — cycle 14, 2/5** (Lower B Oct 18, Upper C Oct 19): Iso-Lateral
  Row 40×11/12/12/10 (all four sets at 40, up from 30/35/40/40 on Oct 9); Front Lat Pulldown
  35×9/9/8 (up from 25/30/35); incline DB press 25×8×3 (was 8/7/6); DB fly 20×10 @0, 9; pec fly
  machine 40×11/10; cable pullover 44×14 then 50×9. Face pull/lateral raise finisher skipped
  on purpose (Upper B, a shoulder/arm day, is tomorrow; shoulders should be ~2 days apart). Cycle 13 closed 4/5 without Lower A.
- **Weekly review Oct 12–18, run Oct 19: no change to the dial (100); no step on this week's data.**
  Nominal deficit 47 kcal/day (93, 97, 139, −93, −79, 68, 102 — two uncontrolled Paris days and a
  restaurant evening); the two weeks at the 100 setting average ~85. Intake 3,112, Move 1,159, steps
  10.8k, sleep 7.3 h. Weight MA7 72.21 (prior 72.34), waist MA7 79.59 (prior 79.83), MA14 79.71
  (79.79): flat-to-down, fresh waist readings 79.3–79.6 (new low 79.3 on Oct 15), Oct 18/19 weight
  72.7 after two high-intake days (food/water). Training: 5 sessions (Upper A, Lower B, Upper B,
  Upper C at Basic Fit, Lower B), 76 hard sets (−17 vs 93: no abs logged, finisher cut), cycle 13
  4/5 (Lower A missing), cycle 14 opened Oct 18; 13 lifts up (3 PRs), 2 flat, 3 down (incline
  press −4% after doing the pec fly first, close-grip row −5% at 70 kg "too heavy", single-arm
  pulldown −2%). Side delts only 4 hard sets, abs 0. Open decision: Yannick's "5+2" idea (5 days
  deficit ~300, 2 planned flexible days, review ~Nov 16) versus holding 100 to the Oct 26 review.
- **Oct 18 `Lower B` (TTL) merged — opens cycle 14** (10 rows, no abs logged): hack squat 70×8 ×3
  @2 then 80×3 @0 (Oct 13: 55/60/65/70×8); seated leg curl 70.5×12 ×3 @2/2/1 (top of the 10–12
  range on all sets, so raise the load next time); leg extension 84.5×11/9/8.
- **Oct 18 daily review (weekly review planned Oct 19):** Oct 16 (Paris trip, uncontrolled day):
  Move 1,421, intake 3,500, nominal −79; Oct 17 (rest/Paris): Move 1,074, intake 3,006, nominal +68;
  steps 19.2k and 18.7k. Oct 18 morning 72.7 kg (+0.6 after two high-intake days), waist 79.6, sleep
  8h47. Yannick finds the planned-deficit boredom real and free days energising; proposed a "5+2"
  structure (5 days deficit ~300, 2 flexible days at maintenance to +200, review ~Nov 16) — his
  choice pending. Oct 16 `Upper C` at Basic Fit merged (4 exercises, partial): pulldown 66×9/9/8,
  wide-grip row 52×17 then 59×13/12/11, incline DB press 26×5, 24×7/6 (pec fly done first, fatigue),
  new Basic Fit pec fly machine 59×15, 66×10/9. Cycle 13 is
  4/5 (Upper A Oct 12, Lower B Oct 13, Upper B Oct 14, Upper C Oct 16; only Lower A is missing).
  Next: Sun Oct 18 Lower B, Upper C, Upper B — a repeated Lower B starts cycle 14, so cycle 13
  closes incomplete at 4/5 (like cycles 8–10) unless Lower A is done first.
- **Oct 16 daily review:** Oct 15 intake was revised by Yannick to 2,800 (Move 707 → nominal
  deficit −93, a small surplus; target intake was 2,607). Breakfast 620 and lunch 711 were exact;
  the Indian restaurant dinner (chicken tikka masala, plain naan, ~50 g rice, two rum cocktails,
  the second very light and the naan small) is an estimate (Claude's first guess was ~3,000).
  Treat the day as directional only; do not compensate. Oct 16 morning 72.1 kg, 79.6 cm, sleep 5h53
  (7:41 train from Mulhouse, by schedule).
- **Oct 15 daily review:** Oct 14 completed (Move 929, intake 2,790) at a nominal 139 kcal deficit
  (a low-Move Upper B day). Oct 15 morning 72.1 kg and 79.3 cm — a new waist low — with a short
  night (6h21) because he went to bed late, not a sleep problem; Oct 15→16 will also be short (7:41
  train from Mulhouse). Cycle 13 is 3/5 (Upper A Oct 12, Lower B Oct 13, Upper B Oct
  14; still to do Lower A and Upper C).
- **Oct 14 `Upper B` (TTL, new layout) merged** (28 rows): OHP 40×6 @0 / 40×4; HS shoulder press
  20×8, 15×12, 17.5×10 (per arm); Flame Sport lateral 2.5×12/10/10 + 0×18; rear-delt machine
  54×12/10/9; incline curl 12.5×11/9/8/8 (PR); HS triceps extension 48.5×12/10/9; preacher
  12.5×12/8/7; cable reverse curl 35×13, 42.5×8 (first session, new baseline); rope pushdown
  43×10/9/8/8. Cycle 13 so far: 12 lifts up (2 PRs), 1 flat, 2 down (close-grip row, single-arm
  pulldown), 2 new.
- **Oct 14 daily review:** Oct 13 completed (Move 1,070, intake 2,973) at a nominal 97 kcal deficit,
  on the 100 target (Oct 5–13 completed days average ~115). Oct 14 morning 72.5 kg (+0.5 after a
  beef dinner), waist 79.5, sleep 7h54 with a night wake from stomach pain that Yannick attributes
  to the beef; single readings, no change. Upper B planned later today.
- **Oct 13 `Lower B` (TTL) merged** (cycle 13, 2nd session): hack squat 55×12, 60×12, 65×10,
  70×8 (first working sets after the 50×10 baseline, big jump); seated leg curl 68×12, 75×7 @0,
  70.5×8 (its first full session; the phone logs it as `Leg curl assis`, the same exercise as the
  Oct 6 `Seated leg curl` sets); leg extension 82×12, 89×10, 82×9. No abs: see the pain note below.
- **Abs soreness (Oct 12–13):** after the Oct 12 Upper A Yannick's abs were very sore (felt on the
  lat pulldown movement); no pain by Oct 13 and he skipped abs on Lower B. Consistent with heavy
  soreness, not an injury; if it recurs or any red flag appears (bulge, pain at rest or worsening,
  fever, vomiting, sudden pop) he should see a doctor. Resume abs normally once pain-free.
  The Oct 13 waist of 80.0 cm (+0.5) is treated as noise.
- **Oct 13 hack squat gain is not like-for-like:** different machine and hands positioned
  differently (more strength) plus a harder push; do not use it as a progression baseline claim.
  The four CSV rows carry this in their note.
- **Oct 12 `Upper A` (TTL) merged — opens cycle 13**, the first export from tracker v2.2 (date and
  names correct). Pulldown 70×11/9/9, row 70×9/9 then 60×12 (note: 70 too heavy, 60 slightly too
  light), bench 65×6/5/5/4 @0, single-arm pulldown 56×10/10, dips +10×8×3. Shrug/lateral
  raise/face pull finisher not logged; Yannick says the logged work already took ~70 minutes.
  He is considering changing the program (see the discussion in the Oct 12 log entry).
- **Oct 10 `Lower A` (TTL) merged — closes cycle 12** (Oct 5 Upper A, Oct 6 Lower B, Oct 7 Upper B,
  Oct 9 Upper C, Oct 10 Lower A: all five once, all at TTL, 94 sets). The phone had saved it with a
  stale Oct 9 date and the jackknife on the oblique slot; both were corrected in the CSV (date
  10/10, exercise `Weighted jackknife`) and app v2.2 fixes the cause. Cycle 11 (Sep 25–Oct 2) had 7
  sessions including the Sep 29 Lower B and Sep 30 Upper B TTL tests. Cycle 12 vs previous exposures:
  15 of 24 comparable exercises up, 5 flat, 4 down, median +2.6%.
  Lower A log: RDL 80×6,6; leg curl 46×12/12/9; back squat 80×5,5,5 + 85×3 (first TTL squat
  session, new rack — not comparable to Basic Fit's 96 e1RM); Glute Drive 80×16/90×15/100×12;
  weighted jackknife 40×12/8/8; ab bench 12.5×15/12.
- **Oct 9 `Upper C · TTL` merged** (17 rows; D.Y. Row/High Row relabelled to Iso-Lateral Row and
  Iso-Lateral Front Lat Pulldown, machine fly sets split out). Incline DB press 25×8/7/6, up 3
  reps on Oct 2; pullover 44×12 on two sets (move up); DB fly still 20×8-9 (drop to 18 kg).
  Upper B and Upper C were revised Oct 9 (see `02_training_program.md`).
- **Full-history review (Oct 9, Jul 19–Oct 9):** 4.8 sessions/week; 27 of 35 exercise series up,
  strength index ~+8% while weight −1.4 kg and waist −2.5 cm (recomp). No measurable link between
  session performance and sleep, deficit, steps or Move within the observed ranges. Weak spots:
  side/rear delts (~7 and ~3 hard sets/week logged versus ~10 and ~9 planned), abs ~9-10 sets/week
  in the latest cycle (the 12-week average of ~6 was dragged down by low-logging weeks; the old
  20–22 target was dropped Oct 10 in favour of ~10-12), incline press and DB lateral raise flat.
  Next training: Upper A on Monday Oct 12 (cycle 13). Decided Oct 10: TTL Lower B now uses
  the seated leg curl (Lower A keeps the lying curl). His Oct 6 note said the last two "kneeling"
  sets (68 kg ×10, ×9 at RIR 1) were a seated curl; the CSV rows were relabelled `Seated leg curl`
  (exercise_order renumbered), so the next seated curl reference is 68 kg ×10/×9.
- **Oct 8 same-venue performance review:** eight TTL workout records Sep 28-Oct 7, including
  Sep 29's equipment test. OHP, incline DB curl, Flame Sport raises, close-grip row and ab bench
  show progress on repeated exposures. Pulldown gained reps but Oct 5's last two sets went to
  RIR 0 versus RIR 1 on Sep 28. Bench top-set Epley is effectively stable, but logged volume fell;
  weighted dips also lost reps on Oct 5. HS triceps extension lost a rep at 46 kg, but Oct 7
  included rope triceps beforehand, making fatigue/order different. Preacher curl's first set
  fell from 20x10 to 12.5x10 at RIR 1. Yannick confirmed Basic Fit uses a weight stack and TTL
  uses plate-loaded Hammer Strength, so cross-venue loads are not comparable. Both of those
  dates are tagged TTL; their exact equipment/load convention still needs clarification before
  calling the drop a true regression or dismissing it. Lower A and Upper C each
  have only one full TTL session; incline press was below its rep target. Equipment-test gains
  are not proof of new muscle. Overall: progress in several lifts, pressing to monitor, no
  established systemic regression or repeated same-setup strength-loss trigger for changing
  Deficit=200. Reassess pressing after its next matched sessions; do not infer muscle gain or
  that a prolonged deficit has no cost from this short window.
- Cycle 10 ran mostly on schedule (Upper A/Lower A/Upper B/Upper C, Sep 19-23), Lower B skipped
  once (fine, one-off). Normal rotation resumed after Budapest on Oct 5.
- **Latest sessions:** Oct 6 `Lower B · TTL` and Oct 7 `Upper B` at ToTheLimitGym, both merged and
  reviewed. Lower B: hack squat improved from the 50×5 @2 equipment test to 50×10 @2, but 55×5 @0
  fell below the 8–12 target; use 50kg across work sets and build reps. Leg extension reached
  82×12 @1 vs the 82×10 test. Ab bench progressed to 12.5×10,9,9 @1. TTL hack squat is a new
  machine baseline; compare only with its TTL test. The two 68kg curl sets (10 and 9 reps) are
  logged as kneeling curls, but the note says seated curl; confirm the machine before comparing or
  editing those rows.
- Upper B: standing OHP 40×5 @1 gives raw Epley e1RM ~46.7kg vs 45.3kg for 40×4 on Sep 30 (+3%).
  Incline DB curl and Flame Sport lateral raises also added reps at the same TTL setup. Yannick
  clarified that the rope pushdown pairs with incline DB curl, and the HS triceps extension pairs
  with preacher curl at TTL. This is a proposed exercise arrangement, not a new active program.
  The Oct 7 export's rope sets are still historically named `Overhead triceps` with a `Triceps
  corde` note; no CSV relabel has been made.
- **Latest sessions merged Oct 7:** Oct 1 `Lower A · TTL`, Oct 2 `Upper C · TTL`, Oct 5
  `Upper A`, Oct 6 `Lower B · TTL`, and Oct 7 `Upper B` at ToTheLimitGym.
  Belt squat, Glute Drive, TTL leg curl/abs, D.Y. Row, High Row, pullover, and lateral raise are
  fresh machine baselines. Upper C dumbbell fly and pec-fly machine sets are now logged separately.
- **RDL progression:** Oct 1 reached 80×6 @2 after the previous 75×8 @2; Epley estimates 96 vs
  95 kg (~1% up). Build toward 80×8 with clean reps.
- **Belt squat at TTL:** Oct 1 used 60 kg for 8, 8, then 4 reps to RIR 0 after a 50×12 set.
  Keep the closest-to-machine setting; try about 55 kg for work sets next time to stay within
  the programmed 8–12 reps without grinding.
- **Incline DB press at TTL:** Oct 2 was 25×6 for three sets @1, with the final rep described as
  messy. This is the first Upper C at the unfamiliar setup, not a regression call; use a lighter
  load next time to get clean reps in the 8–10 target range.
- **Sep 30 Upper B at ToTheLimitGym is merged.** OHP moved to 40×4 @1 (first 40kg exposure; e1RM
  ~2% below the prior 37.5×7 @1, effectively maintained during a load/setup transition). Incline
  curl moved 12→12.5kg with essentially unchanged e1RM. New same-location baselines: shoulder
  press 17.5×8 @1, Flame Sport lateral raise 2.5×9 @1, rear-delt machine, HS triceps extension
  51×10 @1, and preacher curl 20×10×3 @1. No meaningful regression signal.
- **Sep 21-27 training retro:** four sessions, with broadly positive performance. Sep 23 Upper C
  progressed incline DB press (26×7), wide row (52×8), and cable pullover (44×11). Sep 25 Upper B
  set a standing OHP rep PR at 37.5×7 plus progress on lateral raises, overhead triceps, preacher
  curl, and triceps pushdown. Sep 26 Lower B added reps on leg curl/extension and moved weighted
  jackknife to 40kg; hack squat held 50×8 despite Martigues feeling heavier. No systemic regression.
- **Sep 28 Upper A is now merged.** It was performed at the new ToTheLimitGym after Basic Fit
  Saint-Louis closed; its 19 exported set rows have been corrected to `[ToTheLimitGym]`. All
  equipment there is different—including the bench, rack, bar and plates—so the
  entire session is a new venue baseline. Do not classify the 67.5×4 bench result as a regression.
- **yf-tracker v1.6 is deployed and confirmed current on Yannick's phone**, with ToTheLimitGym as
  its own location. The new gym has substantially better leg equipment; Yannick is considering
  replacing back squats with machine work, but no program change is decided yet. First test the
  Lower B and Lower A equipment/setup, then revise from actual experience rather than appearance.
- **YF-UL5 v1.7 imported and active Sep 30** (`yf-tracker-program-v1.7.json`): adds Lower A · TTL
  (belt squat replaces back squat, Glute Drive replaces BSS), Lower B · TTL (hack +
  kneeling iso-lateral curl), Upper C · TTL (D.Y. Row lat slot + HS High Row upper-back slot), with the two TTL
  ab machines replacing the old ab block. v1.4 sessions untouched as Basic Fit/home fallback.
  Upper B now also includes optional location-specific alternatives: Hammer Strength Triceps
  Extension for overhead triceps, and Flame Sport 3PLX machine lateral raise for conventional
  lateral raises. Details in `02_training_program.md`. All TTL machine loads are new baselines.
- **Venue design is under review (Oct 7).** Yannick expects roughly 60% of training at TTL, 20%
  at Basic Fit, 10% at home and 10% in hotels. He wants reliable working-load guidance at each
  setup without a full duplicate session per venue. The prematurely prepared v1.8 program file
  was removed from iCloud. The latest phone export identifies v1.7; a new program version has not
  been agreed.
- Yannick intends to take a **one-year ToTheLimitGym subscription** and will collect the
  manufacturer/model references for its equipment over the coming days. Use that inventory plus
  hands-on session feedback to reassess YF-UL5; do not redesign from machine names alone.
- Once back from the trip, resume the normal 5-day rotation.
- **Live progression targets to remember:**
  - Bench: read **unassisted-only** now (he dropped the spotter ~Sep 10). Target 2×8 @ 67.5kg
    before adding to 70kg. Keep ~1 RIR on top sets since there's no spotter.
  - Incline DB press: stall broken 24→26kg (Sep 14) — building reps back up at 26 before the next jump.
  - Close-grip row: under-loading corrected, now progressing normally from 52kg.
  - Squat: 82.5×5 is the current PR (Sep 20); consolidate at 82.5 before 85.
  - RDL: 75×8 is the current PR (Sep 20), done at RIR 2 — real headroom, don't be shy going up.
  - TTL hack squat: new machine; build clean 8–12 reps at 50kg before increasing, comparing only
    with TTL records.
- **Apple Watch Series 12** acquired ~Sep 20. Expect the Move/red-ring numbers to shift on the new
  sensor. Old-watch training-weekday Move baseline was **≈1085 kcal** (tight cluster across several
  sessions). Plan: once ~1 week of new-watch data exists, compare training-weekday Move at matched
  step counts (steps barely change across watch generations, so they're the anchor) — the average
  delta is the hardware offset, and it should be folded into how you read WADP's Move number
  (BMR₀ = 2000 stays fixed either way).
- **Program-change stance: do NOT re-pitch a switch.** A 4-day Push/Legs + Pull/Legs alternative
  was fully designed and explicitly rejected Sep 16 ("too much sacrifice") — it's saved only as a
  time-crunch fallback for if life (baby/work/travel) makes the 5-day genuinely unsustainable, not
  as a standing option to suggest.

## Health / medical open items

Full detail in `03_health_medical.md`. Quick state:
- **Gilbert's syndrome (likely)**, benign, no treatment needed, not yet formally confirmed by GP.
- **Nocturia investigation**: mostly behavioral/dietary, not a real medical concern, but there was
  a 4-night ~4am wake cluster (Sep 15-18: nightmare/nightmare/pee/dry-thirst) that broke and has
  recurred sporadically since (one more Sep 23). Leading hypotheses: the long cut itself (deficit-
  driven early waking is well documented) and/or dry autumn indoor air (heating season). Next
  bloodwork should add fasting glucose + HbA1c as a low-probability rule-out, alongside ferritin/
  iron/transferrin, vitamin D3, zinc, magnesium, and a repeat bilirubin to confirm Gilbert's.
- **Latest logged sleep**: Oct 7→8, 7h22 (442 min), with one brief wake around 03:00 to pee.
  The wake trigger was not clarified; logged one bathroom trip without assuming bladder-driven
  waking. Oct 6→7 was 8h50 but fragmented (awake about 02:00–04:00), with pee status still unknown.
- **Budapest Oct 3–5:** treat food, alcohol, and sleep as travel noise; do not compensate with
  extra calorie restriction or forced training. Weight and waist were not measured during travel;
  Oct 6 is the first fresh post-trip reading and should be interpreted cautiously.
- **Supplements**: creatine (Nutripure/Creapure) was planned but a start date was never confirmed —
  ask if he's started, so a +1–1.5kg water-weight bump can be correctly attributed rather than
  misread as fat gain. Possibly adding Magnesium Taurine B6. A testosterone-booster product was
  evaluated and declined (his T is already normal; the cut itself was identified as the actual T
  risk, and easing it is the real lever).
- **FODMAP**: he bought 3 Nutripure products (granola, protein bar, spread) specifically to test
  personal tolerance — all contain dates (a confirmed-adjacent fructan risk), the spread also has
  red kidney beans (GOS risk). Testing one at a time; ask if he has results.

## App and data status

- **Dashboard maintenance Oct 1:** Data Entry and Weekly Report now use the current WADP formula
  (2,000 + Move − intake; target deficit 200). Weekly Report uses the training CSV for session
  counts and includes weight/waist moving averages. The old Deep Dive bulk page is marked
  historical. CSV writes from Streamlit and the tracker merge now make bounded local backups in
  `data/backups/`. Routine health entries through Oct 8 morning are recorded. Oct 8's tracker
  merge was a no-op (54 duplicate workouts; latest training Oct 7). The dashboard is responding
  on port 8502.
- **Tracker location fix prepared Oct 7, deployment paused by Yannick:** app source v1.7 now
  selects the gym before starting a workout and refreshes previous sets and weight placeholders
  when the gym changes during a draft, preserving entered sets. The program remains v1.7; no
  training data was changed by this code edit. The separate Sep 28 phone data correction is now
  complete; it did not require deploying this patch.
- **Sep 28 phone venue correction verified complete (Oct 8).** Yannick imported the isolated
  correction and re-exported. `yf-tracker-export-2026-10-08.json` (07:15 UTC) now tags Sep 28
  Upper A as ToTheLimitGym exactly once. All six exercises and 19 sets are unchanged, as are all
  other workouts and the full program config (YF-UL5 v1.7). The export contains 54 workouts,
  zero health days and no new workouts. Basic Fit's latest same-venue pulldown reference is
  Sep 23's 66 kg again; TTL's latest is Oct 5's 70 kg. The CSV was already correct; no CSV write
  was needed. The original Oct 7 backup and isolated correction file remain untouched.
- **Venue-aware improvement plan approved Oct 8, production history gates still required.**
  Yannick considers tracking, Streamlit
  data entry and training exports satisfactory. The unresolved problems are duplicate workouts
  by venue, venue selection within the workout flow, and useful load guidance when returning to
  another setup. He liked the preview and approved continuing the improvement plan. Preserve
  the local public-app patch and actual program v1.7; no production migration or deployment has
  occurred. Historical workouts must remain unchanged during an upgrade, with real-history
  roundtrip, restore and rollback checks required before shipping.
- **Completed private app review build (Oct 8):** `assets/tracker-preview/index.html`, served at
  http://127.0.0.1:8503/ (localhost only; Streamlit remains on 8502). Operational superset rounds,
  substitutions/skipping/custom hotel exercises, first-set load guidance, notes and dated draft
  recovery are implemented. Persistent review data uses separate IndexedDB and offline caches;
  the public tracker, active program, CSVs and original phone exports remain untouched.
- **History-safety gates passed for this review build:** 28 checks with the Oct 8 backup; all
  54 original workouts, health and program preserved exactly through isolated import/export.
  Browser restore/reload, one appended test workout, merger dry run and non-destructive checkpoint
  recovery passed; original source SHA unchanged. Full-history exports carry separate optional
  review metadata. Active draft imports and conflicting metadata are blocked; recovery opens
  the correct superset/replacement. The reviewer scored all three reported fixes resolved.
  Physical iPhone testing and actual deployment remain unperformed; older apps can ignore the
  metadata, so preserve full review backups to restore advanced settings.
- **Reference provenance corrected Oct 8:** the preview's invented Oct 4/5 sample dates looked
  like real Home visits. These now read `Sample visit 1/2/3`, with a source venue on each record.
  A shared free-weight reference from elsewhere is labeled as shared, not `Last on this setup`;
  machine references cannot borrow another venue's history. This was a preview display problem,
  not evidence of corrupted phone history. Original phone exports and CSV records remain unchanged.
- **Overall Upper B revision pending:** after app improvements are finished, review Upper B as
  a whole (exercises, volume, pairings and venue configurations). Do not treat today's preview
  arrangement as final or import a new program yet; active program remains v1.7.

## Communication/relationship notes worth knowing immediately

- He double-checks your math and reasoning and will call out overreach — when he does, actually
  recompute, don't just soften your wording.
- He explicitly rejected one over-engineered idea this month (a 4-day program redesign) for being
  "too much sacrifice" relative to the actual problem (schedule flexibility, not overall time) —
  a reminder that his goals (visible abs + "looking like a lifter") sometimes trade off against
  each other, and he wants that tension named plainly, not smoothed over.
- The `docs/context/` files carry the project memory originally migrated from Claude Code to
  Codex. On Oct 7 Yannick planned to continue in GitHub Copilot inside VS Code. He may explore
  Bevel-inspired presentation later. The venue-aware preview improvement plan was approved Oct 8;
  this does not waive historical-record protection or authorize an untested production deployment.
