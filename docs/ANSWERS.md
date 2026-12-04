# Answers to "Try it yourself"

All answers come from real runs of `lesson.py` on the synthetic sample.

## 1. `python lesson.py --seed 7`

The temperature 0 lines do not change: every seed still gives "software company with 250 employees based in London". At temperature 0 the model always takes the most likely next word, so it never uses the random numbers at all.

Every sampled line (temperature 0.7, 1.0, 1.5) and every step 6 completion changes. With seed 7, step 5 at temperature 1.0 gives "Kestrel Health is a healthcare company with 120 employees based in London", and step 6 gives L-003 "healthcare company with 300 employees based in Berlin". The seed fixes which random numbers are drawn; change it and the picks change.

Step 7 still reports 18 of 18 values as UNSUPPORTED. Different guesses, same problem.

## 2. Fill in L-006's industry as `Healthcare`

L-006 disappears from steps 6 and 7. Its employee count ("50-200") was already filled, so once the industry is filled it has nothing missing, and nothing is generated for it. The report drops to 15 of 15 UNSUPPORTED values.

You may also notice the other records' guesses changed. Each record's seed is the base seed plus its position in the list, and removing L-006 shifted L-007 and L-008 up one place. "Same seed, same output" only holds when everything else is identical too, including the input data. Worth remembering when someone says a model run is reproducible.

The real fix for a missing field is data, not a better guess.

## 3. "About 300 people" in L-008's notes

No. The grounding check only asks "does this value appear somewhere in the record?" The number 300 does appear, in a free-text note written by whoever met them, and the note says "about". The test `test_string_match_is_not_truth` shows the check returning SUPPORTED for 300 on L-008.

So SUPPORTED means "traceable to the record", not "true". A stricter check would also record which field the value came from (a typed CRM field versus a note), and treat note-derived values as needing a human to confirm. That idea comes back in lesson 7.
