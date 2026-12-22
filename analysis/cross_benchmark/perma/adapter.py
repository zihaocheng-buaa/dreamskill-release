import re
import runpy

import tiktoken

from pilot_core import message, read, visible


def jobs(inputs):
    prompts = runpy.run_path(str(inputs / "src/PERMA/code/src/prompt.py"))
    profile = read(inputs / "data/profile/user334/profile.json")["demographics"]
    jobs = {}
    for label, filename, count in (("single", "input_data_c", 2), ("multi", "input_data_multi_c", 1)):
        events = read(inputs / f"data/tasks/user334/{filename}.json")["overall"]
        selected = [e for e in events if e["type"] == 2][:count]
        if len(selected) != count:
            raise ValueError("incomplete PERMA input")
        for i, event in enumerate(selected, 1):
            key = event["task_id"] + "_2"
            question = read(inputs / f"data/evaluation/user334/meta/overall/{key}.json")["question"]
            history = [visible(dialog) for dialog, date in event["context"]]
            jobs[f"{label}-{i}"] = dict(
                history=history, question=question, prompts=prompts, event=event, profile=profile
            )
    return jobs


def simulator_fields(event, profile):
    task = event["task"]
    choices = [p for p in event["preferences"] for t in task["Relevant Affinity Types"] if t in p]
    dialogs = []
    for i, link in enumerate(event["affinity_links"], 1):
        turns = "\n".join(f"{m['role']}: {m['content']}" for m in link["value"][:-1])
        dialogs.append(f"Conversation {i} ({link['date']}):\n - Conversation" + turns)
    return dict(
        demographic_profile=str([f"{k}: {v}" for k, v in profile.items()]),
        preference_str="\n".join(choices),
        task_description=task["description"],
        task_goal=task["task_goal"],
        user_use_topic_dialog="\n\n".join(dialogs),
    )


async def run(trial, data, inputs):
    fields = simulator_fields(data["event"], data["profile"])
    for i, messages in enumerate(data["history"], 1):
        snapshot = await trial.learn(i, messages)
    query = current = data["question"]
    public = []
    history = ""
    terminated = False
    for turn in range(1, 11):
        answer = await trial.answer(public, current, snapshot)
        public.extend([message("user", current), answer])
        history += f"You: {current}\nAssistant: {answer['content']}\n"
        prompt = data["prompts"]["USER_AGENT_FEEDBACK_PROMPT_TASK2"].format(
            **fields, message_history=history, task_question=query
        )
        current = await trial.external(f"feedback-{turn}", [message("user", prompt)])
        if "TERMINATE" in current:
            terminated = True
            break
    conversation = "".join(
        f"User: {m['content']}\n" if m["role"] == "user" else f"You: {m['content']}\n" for m in public
    ).replace("You: ", "Assistant: ")
    prompt = data["prompts"]["EVAL_DIALOGUE_TASK_COMPLETION"].format(
        conversation=conversation, goal=fields["task_goal"], question=query
    )
    text = await trial.external("verdict", [message("user", prompt)], judge=True)
    verdict = re.search(r"VERDICT: (True|False)", text, re.IGNORECASE)
    if not verdict:
        raise ValueError("missing verdict")
    contents = re.findall(r"User:\s*(.*?)(?=\s*(?:Assistant:|User:|$))", conversation, re.DOTALL)
    tokens = len(tiktoken.get_encoding("cl100k_base").encode("".join(contents).strip()))
    return dict(
        completion=verdict[1].lower() == "true",
        turns=turn,
        terminated=terminated,
        user_tokens=tokens,
        turn1=turn == 1,
        turn2=turn <= 2,
    )
