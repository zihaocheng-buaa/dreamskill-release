from .b4_noskill_t1 import run_parallel_noskill_turn1
from .common import user_id_for


async def report_turn1(args, pid, derive, *, level=1):
    directory = args.run_dir / "turn1" / user_id_for(pid)
    noskill = derive(directory, args.verify_model, args.verify_effort, False)
    judge = derive(directory, args.verify_judge_model, args.verify_judge_effort, not args.no_json_mode)
    return await run_parallel_noskill_turn1(
        noskill, judge, source_run_dir=args.run_dir, pid=pid, out_dir=directory, level=level,
        concurrency=args.session_concurrency, max_validation_retries=args.max_validation_retries,
    )
