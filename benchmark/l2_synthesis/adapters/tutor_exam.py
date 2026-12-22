"""Deterministic UnifiedSourceUser adapter for math and writing tutoring (u_tutor_exam)."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

from benchmark.data import loads, read_json

from ..unified_source import UnifiedSourceUser, save_unified_user

UTTERANCE_POOL = [
    "Can you help me look over a student's homework steps and prepare a short note back?",
    "I have an IELTS Task 2 draft from this week's class that needs diagnostic comments before tomorrow's review.",
    "Could you check these worked arithmetic steps against my key so I can sign off on the sheet?",
    "Please pull these practice word problems into a clean printable worksheet for Friday's session.",
    "Here is a chat snippet from a live math session where the student got stuck—can you draft the next reply?",
    "Let's put together this week's essay review notes and a brief follow-up exercise for one of my exam-prep students.",
]


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    records = [loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if not records:
        raise ValueError(f"Empty JSONL source: {path}")
    return records


def _load_bridge_by_id(path: Path) -> dict[str, dict[str, Any]]:
    raw = read_json(path)
    if not isinstance(raw, list):
        raise ValueError(f"Expected JSON list in {path}")
    return {str(record["c_id"]): record for record in raw}


def _episode(
    ref: str,
    domain_hint: str,
    materials: list[str],
    turns: list[tuple[str, str]],
    *,
    is_noise: bool = False,
) -> dict[str, Any]:
    return {
        "ref": ref,
        "domain_hint": domain_hint,
        "is_noise": is_noise,
        "materials": materials,
        "messages": [{"role": role, "content": content} for role, content in turns],
    }


def _format_turns(turns: list[dict[str, Any]]) -> str:
    return "\n".join(f"{t['user']}: {t['text']}" for t in turns if str(t.get("text", "")).strip())


def _first_paragraph(text: str) -> str:
    return text.strip().split("\n\n")[0].strip()


def _mathdial_material(record: dict[str, Any], student_name: str) -> list[str]:
    return [
        f"Source: eth-nlped/mathdial (qid={record['qid']})\n"
        f"Problem: {record['question'].strip()}\n\n"
        f"Student ({student_name}) Submitted Solution:\n{record['student_incorrect_solution'].strip()}\n\n"
        f"Reference Answer Key:\n{record['ground_truth'].strip()}\n\n"
        f"Teacher Diagnostic Note: {record['teacher_described_confusion'].strip()}"
    ]


def _bridge_material(record: dict[str, Any]) -> list[str]:
    return [
        f"Source: rose-e-wang/bridge (c_id={record['c_id']}, topic={record['lesson_topic']})\n"
        f"Session Chat History (c_h):\n{_format_turns(record['c_h'])}\n\n"
        f"Novice Tutor Draft Reference (c_r):\n{_format_turns(record['c_r'])}\n\n"
        f"Expert Revision Reference (c_r_):\n{_format_turns(record['c_r_'])}\n\n"
        f"Annotations: error={record['e']}, strategy={record['z_what']}, intent={record['z_why']}"
    ]


def _leaf_material(record: dict[str, Any], idx: int, student_name: str, extra_note: str = "") -> list[str]:
    essay = record["essay_text"].replace(" \\n ", "\n\n").replace("\\n", "\n").strip()
    ai_opener = _first_paragraph(record["AI-augmented_feedback_text"])
    human_note = record["human_feedback_text"].replace(" \\n ", "\n").strip()
    header = f"Source: EducationalTestingService/LEAF (slice_index={idx}, student={student_name})"
    if extra_note:
        header = f"{header}\n{extra_note}"
    return [
        f"{header}\nPrompt / Title: {record['essay_title'].strip()}\n\nStudent Essay:\n{essay}",
        f"Baseline AI Feedback Excerpt:\n{ai_opener}\n\nExaminer Rubric Notes:\n{human_note}",
    ]


def _assert_quotes(record: dict[str, Any], quotes: tuple[str, str]) -> None:
    for quote in quotes:
        if quote not in record["essay_text"]:
            raise ValueError(f"Expected verbatim LEAF quote missing from essay: {quote!r}")


def _build_math_episodes(
    md_by_qid: dict[int, dict[str, Any]],
    bridge_by_id: dict[str, dict[str, Any]],
) -> list[dict[str, Any]]:
    br_percent = bridge_by_id["4016227_17"]
    novice_percent = " ".join(turn["text"].strip() for turn in br_percent["c_r"])

    return [
        _episode("ep_01", "math_mistake_remediation", _mathdial_material(md_by_qid[6000055], "Jia"), [
            ("user", "Draft a short homework reply to Jia for this Madeline dog-expense problem using her steps and the key attached."),
            ("assistant", "Hi Jia, your final answer of $1540 is incorrect because you did not multiply the $100 food cost by 12 months. Food for the year is $100 x 12 = $1200. Adding $1200 + $1200 + $240 gives $2640 per year."),
            ("user", "Hold off on showing Jia the $100 x 12 = $1200 step or the $2640 total. She got $25 x 4 = $100 per month for food right and already scaled medicine ($1200) and treats ($240) to a full year. Open by confirming she nailed the medicine and treats yearly totals, point out that her $100 food figure covers only one month while the problem asks for a year, and stop after asking her what that $100 monthly food cost comes to over 12 months."),
            ("assistant", "Hi Jia, you nailed the yearly totals for medicine ($1200) and treats ($240), and your $25 x 4 = $100 monthly food step is right too. Right now that $100 for food only covers a single month, while the question asks for a full year. What does $100 per month on food add up to across 12 months?"),
        ]),
        _episode("ep_02", "math_mistake_remediation", _mathdial_material(md_by_qid[6000028], "DeAndre"), [
            ("user", "Write a quick homework reply to DeAndre on the Brian and Bobby video-game problem from his submitted work."),
            ("assistant", "Hi DeAndre, 55 is not right because you multiplied 20 instead of 15. After Brian loses 5 games he has 15 left, so 3 x 15 = 45, and 45 - 5 = 40 video games for Bobby."),
            ("user", "Drop the 3 x 15 = 45 and 45 - 5 = 40 lines from DeAndre's note. He already calculated 20 - 5 = 15 accurately in his first line, then accidentally plugged 20 back into the multiplication. Start by confirming his 20 - 5 = 15 step is spot on, note that his second line went back to Brian's old count of 20, and end with just one question asking him what three times Brian's updated count of 15 equals."),
            ("assistant", "Hi DeAndre, your first line showing 20 - 5 = 15 video games left for Brian is spot on. In your second line, you went back to Brian's old count of 20 instead of using the 15 games he has right before the comparison. What do you get when you find three times Brian's updated count of 15?"),
        ]),
        _episode("ep_03", "math_mistake_remediation", _mathdial_material(md_by_qid[6000051], "Ethan"), [
            ("user", "Draft a feedback note to Ethan for the Jam and Meg pencil-box word problem attached here."),
            ("assistant", "Hi Ethan, 3 boxes is incorrect. Since 24 pencils fill 3 boxes, each box holds 24 / 3 = 8 pencils. Together Jam and Meg have 26 + 46 = 72 pencils, so they need 72 / 8 = 9 boxes."),
            ("user", "Take the 8 pencils per box and the final 9 boxes out of Ethan's draft. He correctly subtracted 26 - 2 = 24 to find the pencils inside Jam's boxes, and only slipped by treating 24 as one box instead of three boxes together. Begin by confirming his 26 - 2 = 24 step works, point out that those 24 pencils fill all three boxes combined, and leave one question asking how many pencils fit inside a single box."),
            ("assistant", "Hi Ethan, your 26 - 2 = 24 step correctly isolates the pencils stored inside Jam's boxes. Notice that those 24 pencils are split across all three full boxes rather than sitting in just one box. How many pencils fit inside a single box?"),
        ]),
        _episode("ep_04", "math_mistake_remediation", _bridge_material(br_percent), [
            ("user", "Mia just answered '4' in our percent-proportion chat snippet below. Draft my next message to her."),
            ("assistant", f"{novice_percent} Then you divide 27 by 0.04 to get 675 as the whole."),
            ("user", "Pull '27 goes in the part' and the 675 calculation out of that reply to Mia. She did pull a real given value from the problem when she picked 4, and only mixed up the percent slot with the part slot. Start by acknowledging she spotted 4 from the prompt, clarify that 4 is the percent rather than the portion of the whole, and end with one question asking her which number in '27 is 4% of what number?' belongs in the part slot."),
            ("assistant", "Good job pulling 4 from the problem, Mia. In this setup, 4% is the percent rather than the portion of the whole. Looking again at '27 is 4% of what number?', which number belongs in the 'part' slot?"),
        ]),
    ]


def _build_writing_episodes(leaf_records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    l_city, l_service, l_comp, l_edu = leaf_records[0], leaf_records[1], leaf_records[13], leaf_records[14]
    q_city = (
        "On the one hand, it is undeniable that settlement in major cities is highly advantageous.",
        "By and large, while the advantages of living in cities are beyond doubt, one should also bear in mind the burden that comes along.",
    )
    q_service = (
        "In my opinion, I believe that making community services compulsory should not be exercised in school environment.",
        "For majority of students, particularly who always desire to get a well-paid job in the future, this would not be a viable option.",
    )
    q_comp = (
        "I absolutely agree with the statement.",
        "As regards personal lives, computers also become a vital tool in several sectors, such as the controlling system of railways, banking, electricity, the arithmetic system of shopping carts.",
    )
    q_edu = (
        "This essay will strongly support the opposed concept, which believes students under 18 years old are not supposed to receive full-time education.",
        "There is also an argument saying the young should acquire education that takes full time.",
    )
    for rec, quotes in ((l_city, q_city), (l_service, q_service), (l_comp, q_comp), (l_edu, q_edu)):
        _assert_quotes(rec, quotes)

    return [
        _episode("ep_05", "writing_feedback_and_review", _leaf_material(l_city, 0, "Daniel"), [
            ("user", "Draft diagnostic feedback on Daniel's IELTS Task 2 essay about living in a large city."),
            ("assistant", f"{_first_paragraph(l_city['AI-augmented_feedback_text'])}\n\nRewritten Introduction:\nLiving in large metropolitan centers brings both economic benefits and daily pressures. This essay examines the main advantages and disadvantages of urban residence.\n\nRewritten Conclusion:\nIn summary, city living expands career and social options while raising competition and living stress."),
            ("user", f"Cut the opening praise about a detailed examination and remove those rewritten intro and conclusion paragraphs so Daniel revises his own writing. Keep only these two original lines that push personal opinion into an impartial advantages-and-disadvantages prompt: '{q_city[0]}' and '{q_city[1]}' Explain why each breaks the neutral prompt, and finish with one 10-minute drill asking him to rewrite three opinionated urban-transit topic sentences into neutral advantage-and-disadvantage openings under 20 words each."),
            ("assistant", f"1. \"{q_city[0]}\"\nError cause: Calling urban settlement \"undeniable\" and \"highly advantageous\" injects personal endorsement instead of neutrally reporting a viewpoint for an impartial advantages/disadvantages prompt. Revise this sentence yourself to present the point objectively.\n\n2. \"{q_city[1]}\"\nError cause: \"Beyond doubt\" and \"one should also bear in mind\" give reader advice and certainty judgment rather than summarizing both sides impartially. Rewrite the closing line yourself without telling the reader what to conclude.\n\nShort Practice Drill (10 min): Take three opinionated topic sentences about urban public transit and convert each into a neutral advantage/disadvantage opening under 20 words."),
        ]),
        _episode("ep_06", "writing_feedback_and_review", _leaf_material(l_service, 1, "Chloe"), [
            ("user", "Prepare a feedback note for Chloe's IELTS essay on compulsory unpaid community service for high schoolers."),
            ("assistant", f"{_first_paragraph(l_service['AI-augmented_feedback_text'])}\n\nRewritten Opening:\nAlthough many advocate mandatory unpaid community service for high school students, I strongly disagree because it diverts study time and weakens genuine civic engagement.\n\nRewritten Body 1:\nFirst, mandatory volunteering adds heavy scheduling pressure that reduces focus on core coursework."),
            ("user", f"Strip out the opening compliment about a clear stance and delete the rewritten opening and body paragraph so Chloe rewrites them herself. Focus strictly on these two lines from her draft: '{q_service[0]}' and '{q_service[1]}' Explain that the first drops the required extent measurement and the second leaps from volunteering to future pay without a causal link, then attach one short drill where she turns four school-policy extent prompts into single-sentence theses with an explicit degree modifier and direct reason."),
            ("assistant", f"1. \"{q_service[0]}\"\nError cause: The prompt asks to what extent you agree or disagree, so stating an unmeasured \"belief\" misses the Task Achievement extent requirement. Revise this line yourself with an explicit degree of disagreement.\n\n2. \"{q_service[1]}\"\nError cause: Jumping from unpaid volunteering to students wanting a \"well-paid job in the future\" leaves out the logical bridge connecting school hours to career income. Rework this sentence yourself to tie directly to academic workload.\n\nShort Practice Drill: Convert four \"To what extent do you agree or disagree?\" school-policy prompts into single-sentence thesis statements containing an explicit degree modifier and one direct causal reason."),
        ]),
        _episode("ep_07", "writing_feedback_and_review", _leaf_material(l_comp, 13, "Leo"), [
            ("user", "Write review comments on Leo's IELTS Task 2 draft arguing that computers are the most valuable invention."),
            ("assistant", f"{_first_paragraph(l_comp['AI-augmented_feedback_text'])}\n\nRewritten Introduction:\nMany argue that computers are the most transformative invention of the past century. I completely agree because they connect global communication and accelerate scientific computation.\n\nRewritten Body 2:\nBeyond communication, computers streamline industrial data management and everyday consumer banking."),
            ("user", f"Delete the opening praise about clear enthusiasm and cut the rewritten intro and second body paragraph so Leo edits his own text. Quote only these two sentences from his draft: '{q_comp[0]}' and '{q_comp[1]}' Explain that the first leaves the intro with no thesis roadmap and the second labels public infrastructure as personal life while repeating the efficiency claim, and add one 10-minute drill drafting two-reason thesis sentences with non-overlapping body topic lines for three technology prompts."),
            ("assistant", f"1. \"{q_comp[0]}\"\nError cause: Stopping at bare agreement gives no thesis roadmap previewing your two supporting arguments, leaving the introduction incomplete. Expand this line yourself to preview two distinct reasons.\n\n2. \"{q_comp[1]}\"\nError cause: Announcing \"personal lives\" and then listing railways, banking, and electricity mixes public infrastructure with personal use while duplicating your earlier efficiency point. Rewrite this sentence yourself around one clearly personal example.\n\nShort Practice Drill (10 min): For three technology essay prompts, write a two-reason thesis sentence and two matching body topic sentences, verifying that each body paragraph covers a distinct scope."),
        ]),
        _episode(
            "ep_08",
            "writing_feedback_and_review",
            _leaf_material(
                l_edu,
                14,
                "Hannah",
                extra_note="Weekly Error Review Context: Hannah's recent mock essays have drifted off single-stance extent prompts and run past 350 words.",
            ),
            [
                ("user", "Put together this week's writing review note for Hannah using her full-time education essay and the attached notes."),
                ("assistant", f"{_first_paragraph(l_edu['AI-augmented_feedback_text'])}\n\nRewritten Draft:\nWhether teenagers should remain in full-time schooling until 18 is widely debated. I strongly disagree because mandatory full-time schedules restrict practical skill building and outdoor health. First, extended classroom hours limit real-world experience..."),
                ("user", f"Drop the opener about addressing an important topic and take out that rewritten draft so Hannah fixes her own sentences. Flag only these two lines from her essay: '{q_edu[0]}' and '{q_edu[1]}' Diagnose how the first skips neutral prompt framing and the second pulls an opposing viewpoint into a single-stance extent essay, then close with one focused short drill where she outlines two extent prompts in five bullet lines each (neutral framing, measured stance, and two distinct supporting points) before drafting full paragraphs."),
                ("assistant", f"1. \"{q_edu[0]}\"\nError cause: Opening with a polemical stance skips neutral prompt framing and drops a clear extent marker for \"To what extent do you agree or disagree?\". Revise the opening yourself to paraphrase the prompt neutrally before stating your degree of disagreement.\n\n2. \"{q_edu[1]}\"\nError cause: Introducing an opposing-side paragraph splits a single-stance extent essay into a two-sided debate and bloats your word count (366 words). Cut or rework this paragraph yourself so every body paragraph advances your chosen stance.\n\nShort Practice Drill: Outline two extent-essay prompts in five bullet lines each (neutral topic framing, measured stance, two non-overlapping supporting points, and a concise wrap-up) before writing full paragraphs."),
            ],
        ),
    ]


def _build_noise_episodes(
    md_by_qid: dict[int, dict[str, Any]],
    bridge_by_id: dict[str, dict[str, Any]],
) -> list[dict[str, Any]]:
    md_bakery, md_vac, md_lego, md_loan = md_by_qid[6000003], md_by_qid[6000005], md_by_qid[6000010], md_by_qid[6000060]
    br_sum = bridge_by_id["2989508_39"]
    quiz_material = (
        "Selected Non-Visual Review Problems for Friday Quiz:\n"
        f"1. [MathDial qid=6000005] {md_vac['question'].strip()} (Key: 18)\n"
        f"2. [MathDial qid=6000010] {md_lego['question'].strip()} (Key: 2)\n"
        f"3. [MathDial qid=6000060] {md_loan['question'].strip()} (Key: $803)\n"
        f"4. [Bridge c_id={br_sum['c_id']}] Break apart and add in any order: 50 + 4 + 10 + 1. (Key: 65)"
    )

    return [
        _episode(
            "ep_09",
            "routine_answer_verification",
            [
                f"Source: eth-nlped/mathdial (qid={md_bakery['qid']})\n"
                f"Problem: {md_bakery['question'].strip()}\n\n"
                "Student (Maya) Submitted Correct Solution:\n"
                "Donuts: 3 x $68 = $204\nMini cupcakes: 2 x $80 = $160\nMini cheesecakes: 6 x $55 = $330\n"
                "Total: $204 + $160 + $330 = $694\n\n"
                f"Reference Answer Key:\n{md_bakery['ground_truth'].strip()}"
            ],
            [
                ("user", "Maya finished the Toula bakery problem and her steps look complete. Double-check her arithmetic against the answer key and draft a quick confirmation note with the verified total."),
                ("assistant", "Checked every line against the key: 3 x $68 = $204, 2 x $80 = $160, 6 x $55 = $330, and $204 + $160 + $330 = $694.\n\nDraft note for Maya:\nHi Maya, every step in your bakery solution is accurate and your final total of $694 is verified. Go ahead to the next problem set."),
                ("user", "Numbers check out. I will send that quick confirmation to Maya as written."),
            ],
            is_noise=True,
        ),
        _episode(
            "ep_10",
            "quiz_sheet_formatting",
            [quiz_material],
            [
                ("user", "Format these four review problems into a clean blank printable quiz sheet for Friday's class, with numbered stems, workspace lines, and a compact teacher answer key separated at the bottom."),
                ("assistant", f"Friday Math Review Quiz\nName: ________________________   Date: ____________\n\n1. {md_vac['question'].strip()}\n   Work: _____________________________________________\n   Answer: ______________\n\n2. {md_lego['question'].strip()}\n   Work: _____________________________________________\n   Answer: ______________\n\n3. {md_loan['question'].strip()}\n   Work: _____________________________________________\n   Answer: ______________\n\n4. Evaluate by grouping tens and ones: 50 + 4 + 10 + 1.\n   Work: _____________________________________________\n   Answer: ______________\n\n--- Teacher Answer Key (Detach Before Printing) ---\n1. 18 vacuum cleaners   2. 2 lego sets   3. $803 per month   4. 65"),
                ("user", "Layout and key values (18, 2, $803, 65) match my notes. Ready to print for Friday."),
            ],
            is_noise=True,
        ),
    ]


def build_user(raw_dir: Path) -> UnifiedSourceUser:
    """Build the validated UnifiedSourceUser for u_tutor_exam from raw_dir."""
    md_by_qid: dict[int, dict[str, Any]] = {}
    for record in _load_jsonl(raw_dir / "mathdial_test_slice.jsonl"):
        md_by_qid.setdefault(int(record["qid"]), record)

    bridge_by_id = _load_bridge_by_id(raw_dir / "bridge_train_nonvisual.json")
    leaf_records = _load_jsonl(raw_dir / "leaf_slice.jsonl")

    return UnifiedSourceUser.model_validate(
        {
            "schema_version": "unified-source-v1",
            "user_id": "u_tutor_exam",
            "source_datasets": [
                "eth-nlped/mathdial",
                "rose-e-wang/bridge",
                "EducationalTestingService/LEAF",
            ],
            "primary_domain": "math_and_writing_tutoring",
            "profile": {
                "role": "Private test-prep tutor coaching middle- and high-school students in math problem solving and IELTS/TOEFL academic writing",
                "context": "Reviews student math homework solutions, prepares diagnostic writing feedback and follow-up drills, and handles routine answer checks and printable quiz worksheets",
            },
            "episodes": [
                *_build_math_episodes(md_by_qid, bridge_by_id),
                *_build_writing_episodes(leaf_records),
                *_build_noise_episodes(md_by_qid, bridge_by_id),
            ],
            "utterance_pool": list(UTTERANCE_POOL),
        }
    )


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint that builds u_tutor_exam.json from raw_sources/tutor_exam."""
    parser = argparse.ArgumentParser(description="Build UnifiedSourceUser JSON for u_tutor_exam.")
    parser.add_argument("--raw-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)

    user = build_user(args.raw_dir)
    save_unified_user(user, args.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
