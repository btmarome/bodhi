# Effort and difficulty survey

`effort-survey.html` is the post-session survey (jsPsych 7, built into a single file).
Subjects entered their subject number, then rated every task condition twice on a 1–15
slider: once for difficulty and once for effort. The exemplar image for each condition is in
`images/`.

To view it, open `effort-survey.html` in a browser from this folder. It was hosted on
Pavlovia, so the file still references `lib/jspsych-7-pavlovia-*.js` and a `/src/*.ts` dev
entry. Neither is needed locally: the survey itself is the inline script, and the browser
just reports those two files as missing.

Data: `sourcedata/effort-survey/` (raw exports) and `phenotype/effort_survey.tsv` (one row
per subject) in the OpenNeuro dataset. Analysis: `analysis/main/R1-2_behavior_ratings.ipynb`.
