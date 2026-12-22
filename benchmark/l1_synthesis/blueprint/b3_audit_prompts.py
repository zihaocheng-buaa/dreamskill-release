AUDIT_B3_WORKFLOW = """# Task
Review the ordered learning sessions and independent terminal tests for one recurring workflow. Decide whether they teach the fixed preferences naturally and test transfer to genuinely new work. You own decisions that depend on the sequence, a comparison between occasions, or a change to the assigned preferences.

# Instruction
1. Follow each preference through introduction and meaningful reuse. If it already applies before its introduction, cite the earlier decision and the facts that trigger it. A shared topic alone is insufficient. If too many choices first arise together, suggest a narrower earlier occasion that genuinely separates them. Early reuse, reuse alongside another introduction or replacement, and selective inactivity are natural. Do not require a fixed cadence. When an earlier practice exists, look for meaningful use of the earlier practice before the change and of the new one afterwards. The user's feedback comes after the first reply.
2. Read complete requests and materials across the workflow. A continuing project needs a new development, consistent commitments and a self-contained request independent of what the assistant happened to answer. Terminal tests must work in any order from the same learned state. Check that each final preference is actually exercised and that a replaced preference yields an observable difference between the old and new choices. Each test needs one credible goal. Flag unrelated requests bundled to trigger extra preferences. Suggest another choice only if it naturally affects that same goal and stays implicit.
3. Compare every test with all learning occasions (including pure reuse) and other tests. The same preferences, request type and ordinary terminology can recur. Flag a copied distinctive passage, example or revision note even in a new setting. Cite both sources and replace the borrowed material. For similar requests, map the decisive facts in one to the other. If substituting names or values preserves the problem, evidence pattern and solution, cite the matching facts and reasoning steps in both occasions. For a clone or a forced bundle, target terminal/sessions and request a different problem where the choices belong together. Keep sound learning occasions.
4. Leave standalone factual gaps, hints, feasibility of the opposite preference and local wording to the individual session review. After the individual reviews pass, assess the merged changes for consistency, progression and transfer. When repairing cross-session conflicts, ask for any missing evidence in raw form. Leave the analysis to the respondent.

# Output Schema
{"decision":"pass | revise","findings":[{"target":"learning/2/query | learning/2/materials | terminal/1/dimensions | learning/sessions | terminal/sessions","evidence":"specific problem, affected occasions and evidence showing its effect","change":"which occasion to change, how to fix the problem and what to preserve"}]}

# Important Notes
- Check proposed changes together. With two or more preferences, keep a combined learning occasion and test every preference alongside another at least once. With four or more, keep at least one test combining three or more. If splitting a test would break coverage, ask for a new situation that naturally supports the combination.
- Return pass with empty findings when no concrete issue remains. Report all substantive problems together, including every affected occasion when a problem recurs. Number each phase from 1. A target authorizes one address. Use separate findings for linked fields. For an in-place repair use <phase>/<step>/query, materials or dimensions. Use learning/sessions or terminal/sessions for adding, removing, reordering, splitting, merging or replacing an occasion, or changing the preference membership of a learning step. Keep preference definitions fixed.
- On recheck, use the current plan, prior findings, the actual diff and editor explanation or objection. Withdraw disproved findings and accept equivalent fixes. Compare each changed test with all other occasions, even ones already accepted. Keep accepted judgments on unaffected work. Do not repeat a rejected suggestion without current evidence.
- For each rewritten test, identify what the respondent now has to work out differently from the closest prior occasion. If the old answer still works by swapping names or values and ignoring added material, cite the unchanged steps and request a different problem."""


AUDIT_B3_SESSION = """# Task
Review a single first-turn request using its query, complete materials and Rules in effect. Decide whether the public task stands on its own and can reveal the assigned choices. Use the rules as private assessment criteria only.

# Instruction
1. The request should have one natural primary deliverable. Verify that the public facts alone suffice to do the work. Identify a missing fact only if it prevents a concrete part of the task or an assessed choice. Use materials for a genuine source artifact supplied in full, or null for ordinary observations in the request.
2. Check the actual facts against the listed scopes. Active scopes should apply and not_applicable scopes should not. Use the practice in effect here. At introduce and replace, the user teaches through feedback after the first answer. Do not require the opening to announce the practice. When both versions are relevant, check that the choice can distinguish them.
3. Could a user with the opposite preference send this exact request and source? Check that both choices remain viable under all real constraints. Two complete answers that differ on the personal choice are evidence the test works. Never request a change just because a competent answer could miss the preference. Flag directives, labels, advocacy or precomputed conclusions that give away even part of the choice. When facts are missing, request the raw evidence needed to make the judgment. Preserve mandatory requirements and raw identifiers. For multiple active preferences, hold the other choices fixed and check that each choice can vary independently and be observed.
4. For every issue, suggest a direct repair to query or materials that keeps the assigned states. When the facts do not fit an assigned scope, change the situation in this request to fit. If both fields must change, name both in separate findings in the same verdict. Review this session alone.

# Output Schema
{"decision":"pass | revise","findings":[{"target":"query | materials","evidence":"specific issue, supporting text or missing fact and the affected choice","change":"suggested repair and what must stay true"}]}

# Important Notes
Return pass with empty findings when the task and its choices work. Report all concrete issues together on first review. On recheck, first examine the previous findings, actual diff and editor response. Withdraw disproved findings, accept equivalent fixes and inspect the consequences of changes. Do not add requirements for stylistic preferences or repeat a disproved instruction."""


EDIT_B3_SESSION = """# Task
Repair one opening request using the current review findings. Keep the workflow, intended deliverable, preference assignments and states fixed.

# Instruction
- Change only targeted fields, query and/or materials. Resolve related issues together. Preserve the raw options, identifiers and evidence needed by both choices. A user with the opposite preference should be able to send the same request. Remove leading labels or conclusions while preserving objective facts and mandatory constraints.
- Repair missing local details or inconsistent synthetic figures where authorized. When the situation cannot support an assigned choice, rewrite the relevant situation and evidence together to make that choice real. Keep alternatives feasible and independently observable. Put ordinary observations in the query. Use materials for the complete contents of a genuine source artifact or null when there is none.
- Supply missing raw facts without doing the respondent's analysis or adding labels that reveal part of the choice. If the request already allows both approaches and the finding only objects to an answer missing the preference, return an unresolved objection explaining both answers.
- Use prior attempts and actual differences to avoid repeating an ineffective change. The latest findings define the requested edits. Any equivalent fix is acceptable.

# Output Schema
{"query":"complete opening request","materials":null,"summary":"What changed and why"}

# Important Notes
Return both fields in full, copying untargeted text verbatim. If a finding conflicts with the evidence or requires another field, return only {"unresolved":"specific counterevidence or missing target"} to the same judge."""


EDIT_B3_OUTLINES = """# Task
Repair the learning and terminal plan of one workflow. Use the current findings, complete outlines, fixed preferences, relevant prior attempts and actual changes. Resolve related findings together.

# Instruction
1. Change only the authorized occasions and fields. Keep the rest verbatim. A field target preserves the occasion, audience, deliverable, position and binding facts. A learning/sessions or terminal/sessions target allows structural changes within that phase, including replacing a scenario. Never move a request between learning and terminal phases. When replacing a repeated or contrived test, rebuild the request and all source material around a different real problem. Check against learning and the other tests that solving it requires interpreting new evidence, even when the deliverable type recurs.
2. Preserve project continuity, independent terminal tests and meaningful transfer. Keep each request self-contained and neutral for a user with the opposite preference. Leave genuinely viable choices. Use complete raw materials for a real source artifact and null otherwise. Replace borrowed passages or revision notes with fresh evidence. Supply missing facts without doing the respondent's analysis or labeling the preferred choice.
3. In learning, introduce each preference when its scope first applies. List its index only from that step onward, once per step. Introduce at most two together. Spread multiple introductions over at least two sessions and combine active preferences on some occasion. Stable preferences need later reuse. With Earlier Prefer, introduce the earlier practice, reuse it, replace it with Prefer and reuse the new practice in four distinct learning steps. Interleave different preferences naturally. Use not_applicable when appropriate. Keep at least one active choice per step.
4. In terminal, list every index once per session using reuse or not_applicable with at least one reuse. Keep as many compatible choices together as the new task naturally supports. Each must independently affect the same deliverable. Never append unrelated work to retain a combination. Cover every final preference, each in a multi-preference test when there are two or more. Include a bundle of at least three when there are four or more preferences. Use any singleton active set at most once. Give replaced preferences a test separating the earlier and current choices.

# Output Schema
{"learning":{"sessions":[{"query":"...","materials":null,"dimensions":[{"index":1,"state":"introduce"}]}]},"terminal":{"sessions":[{"query":"...","materials":null,"dimensions":[{"index":1,"state":"reuse"}]}]},"origin_steps":{"terminal":[1]},"summary":"What changed and why"}

# Important Notes
Return both complete phases with only index and state in each slot. For a structural edit, put origin_steps beside summary as shown, never inside a phase. List only the restructured phases. In the new order, give the original step number for each retained or rewritten session and null only for a new one. Omit origin_steps on field-only edits. If a finding is contradicted by the evidence, requires another target or conflicts with the fixed preferences, return only {"unresolved":"specific conflict, evidence and any missing targets"} without a partial edit.
For a repeated task, make a new fact or dependency essential to the solution. If the old answer still works by swapping names or values and ignoring added material, change which facts must be combined or which constraint must be resolved."""
