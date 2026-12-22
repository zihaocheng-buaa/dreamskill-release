import argparse
import math


EFFORTS = ("none", "minimal", "low", "medium", "high", "xhigh", "max")


def add_request_options(parser):
    parser.add_argument("--max-tokens", type=positive_int, default=65536)
    stream = parser.add_mutually_exclusive_group()
    stream.add_argument("--no-stream", action="store_true", default=True)
    stream.add_argument("--stream", dest="no_stream", action="store_false")
    parser.add_argument("--max-validation-retries", type=nonnegative_int, default=3)


def positive_seconds(value):
    seconds = float(value)
    if not math.isfinite(seconds) or seconds <= 0:
        raise argparse.ArgumentTypeError("expected a finite positive number of seconds")
    return seconds


def positive_int(value):
    result = int(value)
    if result <= 0:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return result


def nonnegative_int(value):
    result = int(value)
    if result < 0:
        raise argparse.ArgumentTypeError("expected a non-negative integer")
    return result


class PersonaIDs(argparse.Action):
    def __call__(self, parser, namespace, values, option_string=None):
        try:
            ids = [int(part) for token in values for part in token.split(",")]
        except ValueError:
            parser.error(f"{option_string} requires integer IDs separated by commas or spaces")
        setattr(namespace, self.dest, ids)


def validate_options(parser, args):
    if args.sessions or args.workflows:
        if args.personas is None or len(args.personas) != 1:
            parser.error("--workflows and --sessions require one explicit persona")
    if args.workflows and args.stop_after not in ("b2", "b3_learning"):
        parser.error("--workflows requires --stop-after b2 or b3_learning")
    if args.sessions and args.stop_after:
        parser.error("--sessions cannot be combined with --stop-after")
    if args.verify_turn1 and (args.stop_after or args.sessions):
        parser.error("--verify-turn1 requires a full publish run")
    if args.session_concurrency is None:
        args.session_concurrency = args.concurrency
