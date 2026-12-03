# Qualitative examples

All qualitative examples in one place: what the teachers saw and picked (section 1), what the trained ADM students pick on live eval states (section 2), live outcomes where two picks were both played out (section 3), and minority picks that did better (section 4). Each figure is the same file as in its source section, which has the selection rules, statistics and caveats; the examples were chosen to illustrate patterns, not as evidence that one label type is better.

**Conventions.** Pre-exec = teacher sees the current screen and candidates only; Lookahead H = 1 also sees each candidate's immediate result; Lookahead H = 4 also sees the actor's next three steps. Students are ADM-4B LoRAs trained on Luna or GPT-5.5 labels of either kind. Success counts are matched held-out continuations or matched live episodes, as stated per section.

## 1. Teacher decisions: what each teacher saw and picked

*Seven states from the 1,727 branch states, the clearest case of each pattern; every teacher picked the same candidate on both calls and the picks differ by ≥ 40 pp in held-out success (draws 4–8, valid only). Source and selection rules: [ARM_TEACHER_PRE_VS_LOOKAHEAD.md](./ARM_TEACHER_PRE_VS_LOOKAHEAD.md#luna-pre-post-k3-examples-20261105).*

**Compact paper figure (two of the seven).**

![Two rows per example. Columns: current screen, action, next screen, lookahead (the actor's next steps) and the teachers that picked it with held-out success. A green "decides" band marks the evidence that separates the candidates, and the other screens are faded. (a) Netflix, band on the next screen: clicking "Netflix payment options" opens the answer page (picked by Lookahead H = 4, 100%), while scrolling shows more billing text (pre-exec, 0%). (b) arXiv, band on the lookahead: after clicking search the actor types "machine learning" and reaches 353,132 results (lookahead, 100%); after going back it clicks the same listing and goes back again (Pre-exec, 0%)](arm_results/luna_pre_post_k3_20261105/examples-compact.png)

[PDF](arm_results/luna_pre_post_k3_20261105/examples-compact.pdf)

### 1a. Seeing the result fixes a guess

**Netflix help page: pre-exec scrolls (0/5); H = 4 click "Netflix payment options", which opens the article (20/20).**

![Netflix help page: pre-exec scrolls (0/5); H = 4 click "Netflix payment options", which opens the article (20/20)](arm_results/luna_pre_post_k3_20261105/example-a2.jpg)

**NYTimes robot block: pre-exec goes to bbc.com, which shows Access denied (1/5); H = 4 go to Google News, which loads (5/5).**

![NYTimes robot block: pre-exec goes to bbc.com, which shows Access denied (1/5); H = 4 go to Google News, which loads (5/5)](arm_results/luna_pre_post_k3_20261105/example-a4.jpg)

### 1b. The three-step tail reveals what one result cannot

**arXiv: go back looks fine after one step but loops (0/19); the search box looks like nothing happened after one step, but the lookahead reaches machine-learning results (5/5).**

![arXiv: go back looks fine after one step but loops (0/19); the search box looks like nothing happened after one step, but the lookahead reaches machine-learning results (5/5)](arm_results/luna_pre_post_k3_20261105/example-b1.jpg)

**Luxembourgish Wikipedia: scrolling answers without finding the abbot (0/20); go back leads to a search that opens Willibrord Scheffer (3/5).**

![Luxembourgish Wikipedia: scrolling answers without finding the abbot (0/20); go back leads to a search that opens Willibrord Scheffer (3/5)](arm_results/luna_pre_post_k3_20261105/example-b4.jpg)

### 1c. The tail misleads: credit for what the actor happened to do next

**West Frisian Wikipedia: H = 4 credits "click, then go back" for the actor's later search (0/5) over the direct search (9/20).**

![West Frisian Wikipedia: H = 4 credits "click, then go back" for the actor's later search (0/5) over the direct search (9/20)](arm_results/luna_pre_post_k3_20261105/example-c2.jpg)

### 1d. Pre-exec is right and the execution evidence misleads

**arXiv Statistics listing: pre-exec stops (8/10); H = 4 click "more" (1/5) because stop has no visible result.**

![arXiv Statistics listing: pre-exec stops (8/10); H = 4 click "more" (1/5) because stop has no visible result](arm_results/luna_pre_post_k3_20261105/example-d1.jpg)

**Norwegian Wikipedia: scrolling to Aktuelt succeeds (12/15); searching opens a convincing Eurovision article but rarely succeeds (1/5).**

![Norwegian Wikipedia: scrolling to Aktuelt succeeds (12/15); searching opens a convincing Eurovision article but rarely succeeds (1/5)](arm_results/luna_pre_post_k3_20261105/example-d2.jpg)

## 2. What the trained students pick on the same live states

*Two replayed eval states where both pre-execution students pick one action and both H = 4 students another. The replay shows what changes, not which side is right. Source: [ARM_TEACHER_PRE_VS_LOOKAHEAD.md](./ARM_TEACHER_PRE_VS_LOOKAHEAD.md#luna-pre-k3-students-20261107).*

![Two replayed eval states. (a) WebVoyager, a quantized Qwen3-8B model card after four alternating scrolls: four of five proposals scroll down, picked by both pre students; one proposes go back, picked by both H = 4 students. (b) Online-Mind2Web 401(k) calculator still on its defaults: two proposals set the starting balance to $0, picked by both pre students; three answer $2,496,238, picked by both H = 4 students.](arm_results/luna_pre_post_k3_20261105/student-examples.png)

[PDF](arm_results/luna_pre_post_k3_20261105/student-examples.pdf)

## 3. Live outcomes where both picks were played out

*States where the pre and H = 4 students disagree and both picks recur in the November 1–4 evaluation episodes (matched by identical screenshot, task and step). W = the H = 4 pick did better, L = worse. Each sheet shows the screen, both picks and one matched episode per side. Outcomes are whole episodes whose later steps other selectors chose, so treat them as anecdotes. Source: [ARM_TEACHER_PRE_VS_LOOKAHEAD.md](./ARM_TEACHER_PRE_VS_LOOKAHEAD.md#luna-pre-k3-student-outcomes-20261107).*

**W1: WebVoyager HF--14, step 2 (GPT-5.5): Pricing opened a 429 rate-limit page. Pre pick click footer "Documentation" (0/1 succeed), H = 4 pick go back (2/2 succeed).**

![W1: WebVoyager HF--14, step 2 (GPT-5.5): Pricing opened a 429 rate-limit page. Pre pick click footer "Documentation" (0/1 succeed), H = 4 pick go back (2/2 succeed).](arm_results/luna_pre_post_k3_20261105/outcome-review-W1-2586.jpg)

**W2: WebVoyager ArXiv--16, step 1 (Luna): this week's gravitational-wave papers. Pre pick search box (0/2 succeed), H = 4 pick click the gr-qc listing (3/3 succeed).**

![W2: WebVoyager ArXiv--16, step 1 (Luna): this week's gravitational-wave papers. Pre pick search box (0/2 succeed), H = 4 pick click the gr-qc listing (3/3 succeed).](arm_results/luna_pre_post_k3_20261105/outcome-review-W2-7262.jpg)

**W3: WebVoyager Allrecipes--6, step 1 (GPT-5.5): access-blocked page. Pre pick go to google.com (0/1 succeed), H = 4 pick new tab, bbcgoodfood.com (5/9 succeed).**

![W3: WebVoyager Allrecipes--6, step 1 (GPT-5.5): access-blocked page. Pre pick go to google.com (0/1 succeed), H = 4 pick new tab, bbcgoodfood.com (5/9 succeed).](arm_results/luna_pre_post_k3_20261105/outcome-review-W3-5324.jpg)

**L1: WebVoyager HF--0, step 6 (GPT-5.5): model card after 4 scrolls, task needs the last-update date. Pre pick click "Files and versions" (2/2 succeed), H = 4 pick go back (0/2 succeed).**

![L1: WebVoyager HF--0, step 6 (GPT-5.5): model card after 4 scrolls, task needs the last-update date. Pre pick click "Files and versions" (2/2 succeed), H = 4 pick go back (0/2 succeed).](arm_results/luna_pre_post_k3_20261105/outcome-review-L1-2809.jpg)

**L2: WebVoyager Apple--40, step 9 (both judges): Vision Pro specs after 4 scrolls, built-in apps further down. Pre pick keep scrolling (8/13 succeed), H = 4 pick go back (0/1 succeed).**

![L2: WebVoyager Apple--40, step 9 (both judges): Vision Pro specs after 4 scrolls, built-in apps further down. Pre pick keep scrolling (8/13 succeed), H = 4 pick go back (0/1 succeed).](arm_results/luna_pre_post_k3_20261105/outcome-review-L2-677.jpg)

**L3: WebVoyager Apple--34, step 1 (GPT-5.5): Apple TV 4K specs. Pre pick click the search icon (24/24 succeed), H = 4 pick click "Entertainment" (2/8 succeed).**

![L3: WebVoyager Apple--34, step 1 (GPT-5.5): Apple TV 4K specs. Pre pick click the search icon (24/24 succeed), H = 4 pick click "Entertainment" (2/8 succeed).](arm_results/luna_pre_post_k3_20261105/outcome-review-L3-6795.jpg)

**alt-W: WebVoyager HF--24, step 5 (GPT-5.5): 429 page on Models. Pre pick search on the error page (0/1 succeed), H = 4 pick go back (1/1 succeed).**

![alt-W: WebVoyager HF--24, step 5 (GPT-5.5): 429 page on Models. Pre pick search on the error page (0/1 succeed), H = 4 pick go back (1/1 succeed).](arm_results/luna_pre_post_k3_20261105/outcome-review-alt-W-3610.jpg)

**alt-L: WebVoyager ArXiv--38, step 2 (Luna): find the arXiv blog. Pre pick click footer "General information" (5/5 succeed), H = 4 pick scroll (0/1 succeed).**

![alt-L: WebVoyager ArXiv--38, step 2 (Luna): find the arXiv blog. Pre pick click footer "General information" (5/5 succeed), H = 4 pick scroll (0/1 succeed).](arm_results/luna_pre_post_k3_20261105/outcome-review-alt-L-3000.jpg)

## 4. Minority picks that did better

*Student picks proposed by fewer of the five candidates than the most-proposed action. On average minority picks do no better than the majority (+0.5 [−3.3, +4.4] pp, 401 states); these are the cases where they did. Source: [ARM_TEACHER_PRE_VS_LOOKAHEAD.md](./ARM_TEACHER_PRE_VS_LOOKAHEAD.md#luna-pre-k3-minority-picks-20261107).*

**Two sensible minority picks, judged on the decision only** (the live verdicts on both tasks proved unreliable, so no success counts are shown).

![Two replayed eval states with a sensible minority pick. (a) Hugging Face model card at step 6, the task needs the last-update date: one proposal clicks the "Files and versions" tab, picked by pre Luna, H = 4 Luna and pre GPT-5.5; the next screen lists files with their update ages. Three proposals go back to the search results, picked by H = 4 GPT-5.5. (b) arXiv home at step 1, the task needs the Electrical Engineering and Systems Science section: one proposal scrolls down the subject list, picked by H = 4 GPT-5.5; the next screen shows that section. Two proposals click the site search icon, picked by the other three students, one reasoning that the section is "typically in the cs.CV … or cs.RO".](arm_results/luna_pre_post_k3_20261105/minority-examples.png)

**Review sheets: every state where a minority pick did at least 50 points better than the majority action.** M = pick played out in two or more episodes; S = one episode only (anecdotal). Lettered boxes mark each candidate; below are one matched episode after the minority pick and one after the majority action. Only three of the nine strongest outcome splits survive a check of the final answers (see source).

**M1.** WebVoyager Allrecipes--2, step 1 (blocked page): minority pick new tab, open foodnetwork.com.

![M1](arm_results/luna_pre_post_k3_20261105/minority-review-M1-2634.jpg)

**M2.** WebVoyager Huggingface--0, step 6: minority pick click "Files and versions".

![M2](arm_results/luna_pre_post_k3_20261105/minority-review-M2-2809.jpg)

**M3.** WebVoyager Google Flights--16, step 3: minority pick click "Tokyo, Japan" (other spot).

![M3](arm_results/luna_pre_post_k3_20261105/minority-review-M3-2836.jpg)

**M4.** WebVoyager ArXiv--13, step 1: minority pick click the search icon (only).

![M4](arm_results/luna_pre_post_k3_20261105/minority-review-M4-7006.jpg)

**M5.** WebVoyager ArXiv--23, step 1: minority pick scroll down.

![M5](arm_results/luna_pre_post_k3_20261105/minority-review-M5-7700.jpg)

**S1.** OM2W 1ab384fb, step 2: minority pick click "Physics" (other spot).

![S1](arm_results/luna_pre_post_k3_20261105/minority-review-S1-208.jpg)

**S2.** WebVoyager Huggingface--37, step 1: minority pick click "Datasets".

![S2](arm_results/luna_pre_post_k3_20261105/minority-review-S2-1678.jpg)

**S3.** WebVoyager ArXiv--23, step 1: minority pick click the search box, type (no Enter).

![S3](arm_results/luna_pre_post_k3_20261105/minority-review-S3-2844.jpg)

**S4.** WebVoyager ArXiv--12, step 6: minority pick scroll down, click.

![S4](arm_results/luna_pre_post_k3_20261105/minority-review-S4-2914.jpg)

**S5.** WebVoyager ArXiv--26, step 1: minority pick click the Astrophysics link.

![S5](arm_results/luna_pre_post_k3_20261105/minority-review-S5-3036.jpg)

**S6.** WebVoyager Huggingface--12, step 2: minority pick scroll down.

![S6](arm_results/luna_pre_post_k3_20261105/minority-review-S6-3088.jpg)

**S7.** WebVoyager Allrecipes--1, step 4: minority pick click the sorting dropdown.

![S7](arm_results/luna_pre_post_k3_20261105/minority-review-S7-3422.jpg)

**S8.** OM2W 905cb530, step 1: minority pick click the search field, type "dermatologist".

![S8](arm_results/luna_pre_post_k3_20261105/minority-review-S8-4425.jpg)

**S9.** WebVoyager Google Flights--14, step 6: minority pick click "London, United Kingdom".

![S9](arm_results/luna_pre_post_k3_20261105/minority-review-S9-4900.jpg)

**S10.** WebVoyager ArXiv--29, step 5 (blank page): minority pick open arxiv.org.

![S10](arm_results/luna_pre_post_k3_20261105/minority-review-S10-5042.jpg)

**S11.** WebVoyager Allrecipes--15, step 1: minority pick reload (F5).

![S11](arm_results/luna_pre_post_k3_20261105/minority-review-S11-5592.jpg)

**S12.** WebVoyager Wolfram Alpha--29, step 1: minority pick type "cat curve", Enter (no click).

![S12](arm_results/luna_pre_post_k3_20261105/minority-review-S12-6649.jpg)

**S13.** WebVoyager Huggingface--28, step 4: minority pick answer.

![S13](arm_results/luna_pre_post_k3_20261105/minority-review-S13-7306.jpg)

**S14.** WebVoyager Google Flights--23, step 1: minority pick click, type "Mumbai", type "Vancouver".

![S14](arm_results/luna_pre_post_k3_20261105/minority-review-S14-7400.jpg)

## Text-only qualitative analyses

- [Qualitative coding of 240 teacher disagreements](./ARM_TEACHER_PRE_VS_LOOKAHEAD.md#reasoning) (LLM coders, no screenshots): 37.1% favour the lookahead pick, 4.2% pre, 58.8% unclear; [coded data](arm_results/luna_pre_vs_k3p_20261103/qualitative_coding.json).
- [Changed picks after immediate post-action evidence](ARM_FORMULATIONS.md#teacher-labels-211-20261011) (collapsed *Changed picks (qualitative)* notes): the largest losses pick a page that looks closer to the goal, from which the fixed continuation fails more often.
