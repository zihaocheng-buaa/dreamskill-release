"""Break down Figure 4 using only metering data and method-owned retrieval counts."""

from collections import Counter, defaultdict
import csv
import json

from collect import HERE, NAMES, PHASES, RUN, read, require, save


def context_counts(directory, method):
    counts = {}
    kinds = {"a_mem": "a_mem_retrieval", "dreamskill": "dreamskill_use"}
    if method not in kinds:
        return counts
    with (directory / "decisions.jsonl").open("rb") as fp:
        for line in fp:
            event = json.loads(line)
            if (
                event["phase"] != "learning"
                or event["data"].get("kind") != kinds[method]
            ):
                continue
            key = event["session_id"], event["turn"]
            require(key not in counts, "Duplicate method retrieval for a learning turn")
            data = event["data"]["data"]
            if method == "a_mem":
                direct, linked = data["direct"], data["linked"]
                refs = [note["index"] for note in direct + linked]
                counts[key] = dict(
                    direct=len(direct),
                    linked=len(linked),
                    repeated=len(refs) - len(set(refs)),
                )
            else:
                counts[key] = dict(skills=len(data["selected"]))
    return counts


def measure(row, costs, context):
    directory = (RUN / row["path"]).resolve()
    method = row["m"]
    levels = ("All", f"L{row['l']}")
    selections = context_counts(directory, method)
    seen = defaultdict(set)
    responder = defaultdict(list)
    with (directory / "calls.jsonl").open("rb") as fp:
        for line in fp:
            call = json.loads(line)
            bucket, role = call["bucket"], call["role"]
            if not call["sent"] or bucket not in PHASES:
                continue
            usage = call["usage"]
            require(
                usage["status"] == "complete" and not call["outcome_unknown"],
                "Unmetered call",
            )
            key = call["session_id"], call["turn"]
            if (
                selections
                and bucket == "learning_answer"
                and role in {"answer", "use.responder.respond"}
            ):
                responder[key].append(call["request"]["messages"])
            for category in ("all", role):
                group = bucket, category
                stats = Counter(
                    calls=1,
                    distinct_turns=int(key not in seen[group]),
                    input_tokens=usage["input_tokens"],
                    output_tokens=usage["output_tokens"],
                    total_tokens=usage["total_tokens"],
                    retried=int(call["attempt"] > 1),
                )
                seen[group].add(key)
                for level in levels:
                    costs[method, level, bucket, category].update(stats)
    if method in {"dreamskill", "a_mem"}:
        require(
            selections and selections.keys() <= responder.keys(),
            "No response for retrieval",
        )
        # Call journals retain paid work even when its method decision is absent.
        # Keep it in the costs and report the coverage gap for context statistics.
        missing = responder.keys() - selections.keys()
        for level in levels:
            context[method, level].update(
                unmatched_turns=len(missing),
                unmatched_calls=sum(len(responder[k]) for k in missing),
            )
        for key, prefix in selections.items():
            observations = Counter(prefix)
            requests = responder[key]
            observations.update(turns=1, calls=len(requests))
            if method == "a_mem" and prefix["direct"]:
                require(
                    all(len(ms) > 1 and ms[1]["role"] == "system" for ms in requests),
                    "Missing memory block",
                )
                require(
                    len({ms[1]["sha256"] for ms in requests}) == 1,
                    "Memory changed within a turn",
                )
                observations.update(
                    with_memory=1, repeated_prefix_calls=len(requests) - 1
                )
            for level in levels:
                context[method, level].update(observations)


def main():
    rows = [
        r for r in read(RUN / "full/live.json")["rows"] if r["engine"] == "deepseek"
    ]
    require(
        len(rows) == len({(r["m"], r["l"], r["u"]) for r in rows}) == 300,
        "Cohort mismatch",
    )
    costs, context = defaultdict(Counter), defaultdict(Counter)
    for row in rows:
        require(row["st"] == "completed", "Missing trajectory")
        measure(row, costs, context)
    with (HERE / "metrics.csv").open(encoding="utf-8") as fp:
        original = {
            (r["method"], r["level"]): r
            for r in csv.DictReader(fp)
            if r["backbone"] == "deepseek"
        }
    for method, name in NAMES.items():
        for level in ("L1", "L2", "L3", "All"):
            for bucket in PHASES:
                expected = int(original[name, level][bucket])
                require(
                    costs[method, level, bucket, "all"]["total_tokens"] == expected,
                    "Mismatch with figure",
                )
    save(
        "response_costs.csv",
        [
            dict(method=NAMES[m], level=level, bucket=bucket, role=role, **values)
            for (m, level, bucket, role), values in sorted(costs.items())
            if values["calls"]
        ],
    )
    save(
        "response_context.csv",
        [
            dict(
                method=NAMES[m],
                level=level,
                matched_turns=v["turns"],
                matched_calls=v["calls"],
                unmatched_turns=v["unmatched_turns"],
                unmatched_calls=v["unmatched_calls"],
                direct=v.get("direct"),
                linked=v.get("linked"),
                repeated=v.get("repeated"),
                with_memory=v.get("with_memory"),
                repeated_prefix_calls=v.get("repeated_prefix_calls"),
                skills=v.get("skills"),
            )
            for (m, level), v in sorted(context.items())
        ],
    )


if __name__ == "__main__":
    main()
