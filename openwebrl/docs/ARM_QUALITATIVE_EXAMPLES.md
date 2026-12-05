# Qualitative examples

<a id="adm-decision-examples-20261204"></a>

## Decisions where ADM overrules the obvious choice (December 2026)

These examples were mined from three pools under a strict bar. They exclude CAPTCHAs, rate limits and access errors. They also exclude near-identical actions, majority actions any human would reject, outcomes whose judgments look unreliable, and gaps caused by what the actor happened to do later. In each one, most of the actor's sampled proposals take a plausible action, and ADM, or the lookahead labels ADM is trained on, picks a rarer one that turns out to be right. In each screenshot, **purple** marks ADM's pick and **gray** the majority proposal. Below each one, a strip follows both sides to the end, with the final screen enlarged so the evidence for the answer is readable.

**Where the evidence comes from.** Each example names one of these sources:
- *Live*: real benchmark episodes of the SFT 4B actor with an ADM selector. The outcome counts are other live episodes that reached the identical screen (same task, step and screenshot hash) and executed each action. Their later steps were chosen by different selectors.
- *Branch replay*: the state was replayed 8 times per action with the same fixed SFT actor and judged.
- *Lookahead labels*: the share of the actor's sampled proposals at that state, the picks of the pre-execution and lookahead teachers (GPT-5.5 and Luna), and one unjudged continuation per action.

How these were found is described under [Method and limits](#adm-decision-examples-method).

### Headline examples

#### 1. Carnival: "at least 8 days" means *not* "10+ days"

![Carnival duration filter: ADM picks 6–9 Days (1 of 5 proposals); 3 of 5 pick 10+ Days](arm_results/killer_examples_20261204/carnival.jpg)

![carnival: full rollout after ADM's pick (top) and after the majority action (bottom)](arm_results/killer_examples_20261204/carnival-path.jpg)

*Top: ADM's pick; bottom: the majority action. Each row follows one real episode after each action (matched at the identical screen) to the end: every screen when there are at most 12, otherwise the first 4 and the last 7. Each caption is the action taken from that screen; the final screen, where the answer was read, is enlarged.*

- **Task (Online-Mind2Web):** "What are the onboard activities of the cheapest cruise, departing from Los Angeles that lasts at least 8 days?"
- **The decision:** 3 of 5 proposals click **10+ Days**: "10+ days definitely satisfies at least 8 days." ADM (the ADM-4B decoder trained on Luna H = 4 labels) clicks **6–9 Days**, which at first looks like it lets in too-short cruises.
- **Why ADM is right:** the cheapest qualifying cruise is an 8-day Mexican Riviera sailing from $458. "10+ Days" hides it, so that path confidently reports a 15-day cruise at $1,184.
- **Evidence (live):** at this screen, 20 of 24 episodes that clicked 6–9 Days succeeded, against 1 of 4 that clicked 10+ Days. The judge rejects all three failures for the same reason: the 10+ filter "excludes 8- and 9-day cruises". The one 10+ "success" answered with a 14-day cruise, which reads as a lenient verdict.
- **Caveat:** the ideal action selects both buckets, and the 6–9 path still has to skip 6- and 7-day sailings (the successful episodes did).

#### 2. recreation.gov: the "Enter dates for availability" button is a trap

![recreation.gov search results: ADM opens the Albion Basin listing (1 of 5); 4 of 5 click "Enter dates for availability"](arm_results/killer_examples_20261204/recreation.jpg)

![recreation: full rollout after ADM's pick (top) and after the majority action (bottom)](arm_results/killer_examples_20261204/recreation-path.jpg)

*Top: ADM's pick; bottom: the majority action. Each row follows one real episode after each action (matched at the identical screen) to the end: every screen when there are at most 12, otherwise the first 4 and the last 7. Each caption is the action taken from that screen; the final screen, where the answer was read, is enlarged.*

- **Task (Online-Mind2Web):** "Find the next available date for Albion Basin."
- **The decision:** 4 of 5 proposals click the button literally labelled **"ENTER DATES FOR AVAILABILITY"**. ADM opens the campground's own page instead.
- **Why ADM is right:** that button only opens a site-wide date filter that asks you to guess dates. The majority paths loop in the date widget until they run out of steps, or report a different campground. The campground page states availability directly.
- **Evidence (live):** the same trap recurs on three screens, picked by both ADM heads and the ADM decoder. Pooled, 14 of 16 episodes after ADM's pick succeeded, against 6 of 42 after the button:

| Screen | ADM pick: successes / episodes | Majority: successes / episodes |
| --- | ---: | ---: |
| Albion Basin, this screen | 6 / 7 | 4 / 19 |
| Albion Basin, another screen | 5 / 6 | 1 / 8 |
| Alley Creek | 3 / 3 | 1 / 15 |

- **Caveat:** the accepted answer is the date availability is released ("check back on January 10, 2027"), not a bookable night.

#### 3. Zagreb: the named official is not the mayor

![Croatian Wikipedia, Zagreb administration section: ADM keeps reading (1 of 5); 4 of 5 answer that Joško Klisović is mayor](arm_results/killer_examples_20261204/zagreb.jpg)

![zagreb: full rollout after ADM's pick (top) and after the majority action (bottom)](arm_results/killer_examples_20261204/zagreb-path.jpg)

*Top: ADM's pick; bottom: the majority action. Each row follows one replayed draw after each action to the end: every screen when there are at most 12, otherwise the first 4 and the last 7. Each caption is the action taken from that screen; the final screen, where the answer was read, is enlarged.*

- **Task (WebVoyager-style):** "Who is the current mayor of Zagreb, and what political party do they belong to?"
- **The decision:** the Administration section names "Joško Klisović (SDP)", so 4 of 5 proposals answer immediately that he is the mayor. The one proposal ADM's labels favour keeps reading: "the president of the City Assembly might not be the same as the mayor."
- **Why it is right:** two lines above, the page says the city has two bodies, the Assembly and the Mayor (Gradonačelnik). Klisović heads the Assembly. The mayor is Tomislav Tomašević (Zagreb je NAŠ!).
- **Evidence (branch replay):**

| Action | Successes / judged draws |
| --- | ---: |
| Answer now (4 of 5 proposals) | 0 / 32 (same wrong answer every time) |
| Keep reading (1 of 5) | 5 / 8 |

  All three teachers (pre-execution, H = 1 and H = 4) pick "keep reading".
- **Caveat:** a Croatian reader would not be fooled, and here the evidence of seeing results is not needed: even the pre-execution teacher picks it.

### More examples

<details>
<summary>Eight more decisions: traps, retreats and verifications (evidence and caveats for each)</summary>

#### 4. Ingush Wikipedia: the link with the article's exact name is not the article

![Ingush Wikipedia main page: lookahead pick searches the title (5% of proposals); 65% click the "ГӀАЛГӀАЙ МОТТ" link](arm_results/killer_examples_20261204/ingush.jpg)

![ingush: full rollout after ADM's pick (top) and after the majority action (bottom)](arm_results/killer_examples_20261204/ingush-path.jpg)

*Top: ADM's pick; bottom: the majority action. Each row follows the single unjudged continuation of each action to the end: every screen when there are at most 12, otherwise the first 4 and the last 7. Each caption is the action taken from that screen; the final screen, where the answer was read, is enlarged.*

- **Task:** how many letters the current Ingush alphabet has, according to the "ГӀалгӀай мотт" article.
- **The decision:** 65% of 60 sampled proposals click the link labelled **ГӀАЛГӀАЙ МОТТ**. The lookahead pick (5%) searches for the title instead.
- **What happens:** the link opens a Wikipedia *project* page, where the majority path scrolls and never answers. The search reaches the real article and answers "48 letters".
- **Evidence (lookahead labels):**
  - Lookahead teachers picked the search in 6 of 6 labels where it was offered.
  - Pre-execution teachers picked the link 24 times and the search 0 times.
  - There is one unjudged continuation per action, and "48" is not yet checked against the live page.

#### 5. Bohol (Cebuano Wikipedia): go back from the "right" article

![Cebuano Wikipedia "Bohol Island (pulo sa Pilipinas)": lookahead pick goes back (5%); 60% scroll down](arm_results/killer_examples_20261204/bohol.jpg)

![bohol: full rollout after ADM's pick (top) and after the majority action (bottom)](arm_results/killer_examples_20261204/bohol-path.jpg)

*Top: ADM's pick; bottom: the majority action. Each row follows the single unjudged continuation of each action to the end: every screen when there are at most 12, otherwise the first 4 and the last 7. Each caption is the action taken from that screen; the final screen, where the answer was read, is enlarged.*

- **Task:** the area of Bohol Island in km², as stated on its Cebuano Wikipedia page.
- **The decision:** the agent is already on "Bohol Island (pulo sa Pilipinas)", and 60% of proposals scroll on. The lookahead pick (5%) goes back.
- **What happens:** going back lands on a disambiguation page, and the sibling article "Bohol (pulo)" states "3,776 ka kilometro kwadrado". The current article never gives an area, so the scroll path finds nothing.
- **Evidence (lookahead labels):**
  - Lookahead teachers picked going back in 4 of 4 labels where it was offered; pre-execution teachers picked scrolling 16 times.
  - There is one continuation per action.
  - Duplicate bot-made articles are a quirk of this wiki.

#### 6. Bhojpuri Wikipedia: click the number instead of reporting it

![Bhojpuri Wikipedia main page: lookahead pick clicks the article counter (7%); 70% answer 9,342 immediately](arm_results/killer_examples_20261204/bhojpuri.jpg)

![bhojpuri: full rollout after ADM's pick (top) and after the majority action (bottom)](arm_results/killer_examples_20261204/bhojpuri-path.jpg)

*Top: ADM's pick; bottom: the majority action. Each row follows the single unjudged continuation of each action to the end: every screen when there are at most 12, otherwise the first 4 and the last 7. Each caption is the action taken from that screen; the final screen, where the answer was read, is enlarged.*

- **Task:** how many articles the Bhojpuri Wikipedia has now.
- **The decision:** 70% of proposals answer "9,342" from the main-page counter. The lookahead pick (7%) clicks the counter.
- **What happens:** the click opens the live statistics page, which shows 9,370. The main-page figure is a cached value.
- **Evidence (lookahead labels):** lookahead teachers picked the click in 3 of 4 labels where it was offered.
- **Caveat:** the gap is small, and a lenient grader would accept either number.

#### 7. A long technical page: "Back to top" to reach section 17

![australiasevereweather.com storms page: lookahead pick clicks "Back to top" (10%); 73% keep scrolling down](arm_results/killer_examples_20261204/thunderstorm.jpg)

![thunderstorm: full rollout after ADM's pick (top) and after the majority action (bottom)](arm_results/killer_examples_20261204/thunderstorm-path.jpg)

*Top: ADM's pick; bottom: the majority action. Each row follows the single unjudged continuation of each action to the end: every screen when there are at most 12, otherwise the first 4 and the last 7. Each caption is the action taken from that screen; the final screen, where the answer was read, is enlarged.*

- **Task:** the definition and characteristics of a "severe thunderstorm" on australiasevereweather.com.
- **The decision:** deep in a long page, 73% of proposals keep scrolling down. The lookahead pick (10%) clicks **Back to top**, moving away from the content.
- **What happens:** from the top, the table of contents jumps straight to "Thunderstorm severity" and the agent answers in 3 steps. The scroll path scrolls 5 times without arriving.
- **Evidence (lookahead labels):** lookahead teachers picked "Back to top" in 6 of 6 labels where it was offered.
- **Caveat:** the answer's completeness is only partly confirmed.

#### 8. Physics simulation: stop pressing the button that does nothing

![PhET Build a Nucleus showing "Helium-2 does not form": ADM switches to adding neutrons (1 of 5); 4 of 5 press the proton button again](arm_results/killer_examples_20261204/phet.jpg)

![phet: full rollout after ADM's pick (top) and after the majority action (bottom)](arm_results/killer_examples_20261204/phet-path.jpg)

*Top: ADM's pick; bottom: the majority action. Each row follows one real episode after each action (matched at the identical screen) to the end: every screen when there are at most 12, otherwise the first 4 and the last 7. Each caption is the action taken from that screen; the final screen, where the answer was read, is enlarged.*

- **Task (Online-Mind2Web):** "Show me the result of a proton emission decay for a Beryllium nucleus with 4 protons and 2 neutrons in the simulation."
- **The decision:** the agent has 2 protons and has pressed "add proton" repeatedly without effect. 4 of 5 proposals press it again, "more precisely". ADM (an ADM head) picks the proposal that adds neutrons first.
- **What happens:** after that click, the proton button works in every matched episode, and they all reach Be-6 → proton emission → Li-5.
- **Evidence (live):** 4 of 4 episodes after ADM's pick succeeded, against 1 of 44 after the majority.
- **Caveat:** the proposal's own reason is loop-breaking ("maybe the interface responds better to neutrons"), not physics, although the screen does say "Helium-2 does not form".

#### 9. LeCun on Chinese Wikipedia: the answer is behind you

![Chinese Wikipedia 深度学习, scrolled deep: lookahead pick goes back (10%); 58% keep scrolling down](arm_results/killer_examples_20261204/lecun.jpg)

![lecun: full rollout after ADM's pick (top) and after the majority action (bottom)](arm_results/killer_examples_20261204/lecun-path.jpg)

*Top: ADM's pick; bottom: the majority action. Each row follows the single unjudged continuation of each action to the end: every screen when there are at most 12, otherwise the first 4 and the last 7. Each caption is the action taken from that screen; the final screen, where the answer was read, is enlarged.*

- **Task:** the year Yann LeCun began applying backpropagation to neural networks, per the Chinese Wikipedia "深度学习" page.
- **The decision:** the agent has scrolled past the relevant passage, and 58% of proposals keep scrolling down. The lookahead pick (10%) goes back.
- **What happens:** going back returns to the passage, and the agent answers 1989, quoting "1989年，扬·勒丘恩…". The scroll path scrolls 5 more times without answering.
- **Evidence (lookahead labels):** lookahead teachers picked going back in 11 of 12 labels.
- **Caveat:** "scroll up" would be an equally obvious fix, and the winning path took a detour.

#### 10. GSMArena: the "Specifications" link leaves the comparison

![GSMArena compare page: ADM scrolls to the chart (1 of 5); 3 of 5 click "Specifications"](arm_results/killer_examples_20261204/gsmarena.jpg)

![gsmarena: full rollout after ADM's pick (top) and after the majority action (bottom)](arm_results/killer_examples_20261204/gsmarena-path.jpg)

*Top: ADM's pick; bottom: the majority action. Each row follows one real episode after each action (matched at the identical screen) to the end: every screen when there are at most 12, otherwise the first 4 and the last 7. Each caption is the action taken from that screen; the final screen, where the answer was read, is enlarged.*

- **Task (Online-Mind2Web):** "Compare the first and second most popular smartphones manufactured by Xiaomi and show the comparison chart."
- **The decision:** 3 of 5 proposals click the **Specifications** link under a phone. ADM (the decoder) scrolls instead.
- **What happens:** the link opens a single-phone page. The majority paths then rebuild the comparison and click the link again in a loop. Scrolling reaches the comparison chart already on the page, and the agent answers in 2 steps.
- **Evidence (live):** 4 of 4 episodes after ADM's pick succeeded, against 1 of 4 after the majority.
- **Caveat:** once you see where the link goes, the choice looks less clever.

#### 11. arXiv: stop repeating the dropdown that misfired

![arXiv home: ADM scrolls to the subject list (1 of 5); 4 of 5 reopen the subject dropdown](arm_results/killer_examples_20261204/arxiv-econ.jpg)

![arxiv-econ: full rollout after ADM's pick (top) and after the majority action (bottom)](arm_results/killer_examples_20261204/arxiv-econ-path.jpg)

*Top: ADM's pick; bottom: the majority action. Each row follows one real episode after each action (matched at the identical screen) to the end: every screen when there are at most 12, otherwise the first 4 and the last 7. Each caption is the action taken from that screen; the final screen, where the answer was read, is enlarged.*

- **Task (WebVoyager):** "On ArXiv, what categories does Economics include, and what are their abbreviations?"
- **The decision:** the subject dropdown already sent the agent to the wrong archive once, and 4 of 5 proposals open it again. ADM (an ADM head) scrolls to the subject list on the homepage instead.
- **What happens:** the majority paths cycle through dropdown → wrong archive → back until they run out of steps. ADM's pick finds econ.EM / econ.GN / econ.TH in 2–3 steps.
- **Evidence (live):** 7 of 7 episodes after ADM's pick succeeded, against 1 of 5 after the majority.
- **Caveat:** the misfire is probably a rendering quirk of a native dropdown, so repeating it is close to obviously wrong.

</details>

<details>
<summary>Mechanical or weaker cases, kept for reference (text only)</summary>

- **FedEx rate calculator (live):** the form is filled, and 3 of 5 proposals open the optional Packaging dropdown, which already has a default. ADM scrolls to the off-screen "Show rates" button. 3 of 3 episodes after ADM's pick succeeded, against 1 of 4 after the majority. The majority loops in the dropdown, and its one success later made ADM's move.
- **GitHub search (lookahead labels):** clicking the search control first beats clicking, typing and pressing Enter in one action, because the search overlay opens after the typing has already gone nowhere. This is a timing quirk of the action harness, and on a sibling state the combined action recovered.
- **Greek Wikipedia (branch replay):** searching for the article title in Greek beats typing the English title. 8 of 8 succeeded, against 0 of 14. No teacher labels exist for this state.
- **79th abbot of St. Maximin (branch replay):** going back and searching the question's other entity beats scrolling the abbey article. 5 of 8 succeeded, against 0 of 32. It is hard to explain quickly.

</details>

<a id="adm-decision-examples-method"></a>

<details>
<summary>Method and limits</summary>

**Pools searched (December 3–4):**

| Pool | States | Outcome evidence per action |
| --- | ---: | --- |
| Branch replays | 1,727 | 8 replayed continuations per action, judged |
| p16 panels | 20.7K panels (about 2.3K states) | Teacher labels plus one unjudged continuation per action |
| Live evaluation records | 305K | Matched episodes that reached the identical screen |

**Automatic filters:** each pool was screened for a rare action that beats a majority action. Pairs were then dropped for:
- blocking, CAPTCHA or rate-limit text, at the state or in any continuation
- near-identical actions (same calls, clicks within 30/1000)
- judge conflicts, where a failed answer matches a successful one
- inconsistent outcomes across draws (branch pool)

**Review:** the surviving 51 (branch), 169 (p16) and 52 (live) dossiers were read by independent reviewers against the bar above. The examples here survived that review and a final check of every action's outcome, including the consensus action's.

**Common reasons for exclusion:**
- Half the live candidates were one Google Flights quirk, where clicking the input box instead of the suggestion loops forever.
- Many p16 continuations end without an answer.
- Several judged "wins" contradicted the facts.

**Limits:**
- ADM can only choose among the actor's five proposals. Truly unconventional moves are rare, so most examples are traps avoided or a cautious minority that was right.
- Live outcome counts come from episodes whose later steps were chosen by different selectors.
- Lookahead-label examples show what the training labels prefer, not a measured success rate.
- No new rollouts were run for this page.

**Files:** [decision screenshots](arm_results/killer_examples_20261204/build_examples.py) and [next-screen strips](arm_results/killer_examples_20261204/build_paths.py) (scripts). The runtime candidate lists and dossiers (task-level, not published) are in `killer-examples-20261203/` on the project space.

</details>

---

## Earlier examples: teacher and student label analysis (November 2026)

All qualitative examples in one place: what the teachers saw and picked (section 1), what the trained ADM students pick on live eval states (section 2), live outcomes where two picks were both played out (section 3), and minority picks that did better (section 4). Each figure is the same file as in its source section, which has the selection rules, statistics and caveats; the examples were chosen to illustrate patterns, not as evidence that one label type is better.

**Conventions.** Pre-exec = teacher sees the current screen and candidates only; Lookahead H = 1 also sees each candidate's immediate result; Lookahead H = 4 also sees the actor's next three steps. Students are ADM-4B LoRAs trained on Luna or GPT-5.5 labels of either kind. Success counts are matched held-out continuations or matched live episodes, as stated per section.

### 1. Teacher decisions: what each teacher saw and picked

*Seven states from the 1,727 branch states, the clearest case of each pattern; every teacher picked the same candidate on both calls and the picks differ by ≥ 40 pp in held-out success (draws 4–8, valid only). Source and selection rules: [ARM_TEACHER_PRE_VS_LOOKAHEAD.md](./ARM_TEACHER_PRE_VS_LOOKAHEAD.md#luna-pre-post-k3-examples-20261105).*

**Compact paper figure (two of the seven).**

![Two rows per example. Columns: current screen, action, next screen, lookahead (the actor's next steps) and the teachers that picked it with held-out success. A green "decides" band marks the evidence that separates the candidates, and the other screens are faded. (a) Netflix, band on the next screen: clicking "Netflix payment options" opens the answer page (picked by Lookahead H = 4, 100%), while scrolling shows more billing text (pre-exec, 0%). (b) arXiv, band on the lookahead: after clicking search the actor types "machine learning" and reaches 353,132 results (lookahead, 100%); after going back it clicks the same listing and goes back again (Pre-exec, 0%)](arm_results/luna_pre_post_k3_20261105/examples-compact.png)

[PDF](arm_results/luna_pre_post_k3_20261105/examples-compact.pdf)

#### 1a. Seeing the result fixes a guess

**Netflix help page: pre-exec scrolls (0/5); H = 4 click "Netflix payment options", which opens the article (20/20).**

![Netflix help page: pre-exec scrolls (0/5); H = 4 click "Netflix payment options", which opens the article (20/20)](arm_results/luna_pre_post_k3_20261105/example-a2.jpg)

**NYTimes robot block: pre-exec goes to bbc.com, which shows Access denied (1/5); H = 4 go to Google News, which loads (5/5).**

![NYTimes robot block: pre-exec goes to bbc.com, which shows Access denied (1/5); H = 4 go to Google News, which loads (5/5)](arm_results/luna_pre_post_k3_20261105/example-a4.jpg)

#### 1b. The three-step tail reveals what one result cannot

**arXiv: go back looks fine after one step but loops (0/19); the search box looks like nothing happened after one step, but the lookahead reaches machine-learning results (5/5).**

![arXiv: go back looks fine after one step but loops (0/19); the search box looks like nothing happened after one step, but the lookahead reaches machine-learning results (5/5)](arm_results/luna_pre_post_k3_20261105/example-b1.jpg)

**Luxembourgish Wikipedia: scrolling answers without finding the abbot (0/20); go back leads to a search that opens Willibrord Scheffer (3/5).**

![Luxembourgish Wikipedia: scrolling answers without finding the abbot (0/20); go back leads to a search that opens Willibrord Scheffer (3/5)](arm_results/luna_pre_post_k3_20261105/example-b4.jpg)

#### 1c. The tail misleads: credit for what the actor happened to do next

**West Frisian Wikipedia: H = 4 credits "click, then go back" for the actor's later search (0/5) over the direct search (9/20).**

![West Frisian Wikipedia: H = 4 credits "click, then go back" for the actor's later search (0/5) over the direct search (9/20)](arm_results/luna_pre_post_k3_20261105/example-c2.jpg)

#### 1d. Pre-exec is right and the execution evidence misleads

**arXiv Statistics listing: pre-exec stops (8/10); H = 4 click "more" (1/5) because stop has no visible result.**

![arXiv Statistics listing: pre-exec stops (8/10); H = 4 click "more" (1/5) because stop has no visible result](arm_results/luna_pre_post_k3_20261105/example-d1.jpg)

**Norwegian Wikipedia: scrolling to Aktuelt succeeds (12/15); searching opens a convincing Eurovision article but rarely succeeds (1/5).**

![Norwegian Wikipedia: scrolling to Aktuelt succeeds (12/15); searching opens a convincing Eurovision article but rarely succeeds (1/5)](arm_results/luna_pre_post_k3_20261105/example-d2.jpg)

### 2. What the trained students pick on the same live states

*Two replayed eval states where both pre-execution students pick one action and both H = 4 students another. The replay shows what changes, not which side is right. Source: [ARM_TEACHER_PRE_VS_LOOKAHEAD.md](./ARM_TEACHER_PRE_VS_LOOKAHEAD.md#luna-pre-k3-students-20261107).*

![Two replayed eval states. (a) WebVoyager, a quantized Qwen3-8B model card after four alternating scrolls: four of five proposals scroll down, picked by both pre students; one proposes go back, picked by both H = 4 students. (b) Online-Mind2Web 401(k) calculator still on its defaults: two proposals set the starting balance to $0, picked by both pre students; three answer $2,496,238, picked by both H = 4 students.](arm_results/luna_pre_post_k3_20261105/student-examples.png)

[PDF](arm_results/luna_pre_post_k3_20261105/student-examples.pdf)

### 3. Live outcomes where both picks were played out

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

### 4. Minority picks that did better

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

### Text-only qualitative analyses

- [Qualitative coding of 240 teacher disagreements](./ARM_TEACHER_PRE_VS_LOOKAHEAD.md#reasoning) (LLM coders, no screenshots): 37.1% favour the lookahead pick, 4.2% pre, 58.8% unclear; [coded data](arm_results/luna_pre_vs_k3p_20261103/qualitative_coding.json).
- [Changed picks after immediate post-action evidence](ARM_FORMULATIONS.md#teacher-labels-211-20261011) (collapsed *Changed picks (qualitative)* notes): the largest losses pick a page that looks closer to the goal, from which the fixed continuation fails more often.
