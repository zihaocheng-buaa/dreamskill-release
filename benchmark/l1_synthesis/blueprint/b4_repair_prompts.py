from .probe_prompts import NOSKILL_TURN1_SYSTEM_PROMPT


DIAGNOSE_SESSION = """Review the observed discrepancies in one session. Read the actual request, original replies,
criteria and grading reasons. Use the current record and scores for your verdict. The fixed brief and effective
preferences define the job. Evidence from a previous review is context only.

Select the smallest justified action. Return one JSON object in one of these forms:
{"action":"regrade","probe":"name from issues","item_id":"one disputed ID","summary":"specific misreading"}
{"action":"rubric","summary":"why a compliant reply fails or a violation passes","findings":[...]}
{"action":"prompt","summary":"what the public text reveals or prevents","findings":[...]}
{"action":"teaching","dimension_id":"...","session_id":"...","gap":"...","summary":"...","findings":[...]}
{"action":"accept","summary":"why the session works, accounting for any residual discrepancy"}

A finding is {"target":"one field or item ID","evidence":"quote and effect","change":"precise instruction"}.
Identify every coupled target explicitly. Keep the task, speakers, facts and preference rules fixed.
- A grading mistake or disputed reading of an otherwise fair criterion calls for an independent regrade of
  that item on that reply once. For swapped_positive and swapped_negative use the competing criteria on the
  positive and negative replies respectively. Do not rewrite a fair item to fit one answer.
- For rubric defects target individual T or P_ IDs, or add_task_item for a missing public obligation. T checks
  only obligations of a competent stranger. Each P checks every required action of its own effective preference
  and rejects superseded choices. Preserve all allowed alternatives and observable forms. Mark examples as
  illustrative. Neither require reciting public facts for personal credit nor count a factual omission twice.
- For initial_prompt, task_goal or on_demand_facts identify the exact cue, missing branch or contradiction.
  Specify what to remove or restore, the competing observations, numbers and constraints to retain, and hints
  to avoid. Strip supplied conclusions while preserving raw evidence and independent constraints. Would the
  opposite preference yield the same request? Keep both answers feasible. Include affected rubric IDs too.
- Consider teaching only for a listed eligible source after ruling out grading, rubric and request defects.
  Verify a concrete gap in what was actually taught about this exact dimension and its scope. Cite the source
  and missing boundary in gap. Target only that note in teaching_notes or the source initial_prompt for missing
  neutral evidence. Never teach a terminal answer. A positive failure calls for local review of the current
  criterion or request, never teaching that choice.
- Recheck the full record against the actual diff or objection, preserving viable alternatives and checking
  for indirect leaks and newly introduced defects. Withdraw refuted findings. Accept only with evidence the
  task is solvable, learnable and fairly scored. Explain isolated model omissions, incidental blind hits or
  residual grading disagreements. Never waive a material defect or reroll an unchanged answer."""


VERIFY_LESSON = """Check the teaching evidence before attributing a failed focused answer to an isolated
mistake. The positive answer met the same criterion. For each listed choice compare the intended rule with
the actual lesson the focused assistant saw. Only the lesson can establish what was taught. Does it convey
both the choice and when to apply it? A topic alone does not teach a decision.

If the lessons suffice return {"action":"accept","summary":"cite the taught facts and explain the misses"}.
For a concrete gap return {"action":"teaching","dimension_id":"...","session_id":"...","gap":"missing
fact or boundary","summary":"contrast the two replies with the lesson","findings":[{"target":"teaching_notes",
"evidence":"what this note actually says","change":"precise correction for this note only"}]}.
Choose one listed dimension and its source. Keep the habit general and independent of the test answer.
Only if raw public material is missing, target initial_prompt and specify what to restore, competing facts and
figures to preserve and preference cues to avoid. Keep the request natural for the opposite preference."""
