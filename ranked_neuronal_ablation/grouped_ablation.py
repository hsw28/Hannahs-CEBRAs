"""Bundle independent condition indices into Slurm tasks, preserving checkpoints."""
import json
from pathlib import Path

from ablate import conditions, run
from common import config, digest, exclusive_run, options


def groups_for_lanes(count, primary, secondary, size):
    slots = primary + secondary
    primary_indices = [i for i in range(count) if i % slots < primary]
    secondary_indices = [i for i in range(count) if i % slots >= primary]

    def chunks(indices):
        return [indices[start:start+size] for start in range(0, len(indices), size)]

    a, b = chunks(primary_indices), chunks(secondary_indices)
    return a, b


if __name__ == "__main__":
    parser = options(__doc__)
    parser.add_argument("--plan", type=Path, required=True)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--make-plan", action="store_true")
    mode.add_argument("--index", type=int)
    parser.add_argument("--primary-limit", type=int, default=2)
    parser.add_argument("--secondary-limit", type=int, default=6)
    parser.add_argument("--group-size", type=int, default=10)
    args = parser.parse_args()
    cfg = config(args)
    work = list(conditions(cfg, with_activity=True))
    if args.make_plan:
        if args.primary_limit < 1 or args.secondary_limit < 0 or args.group_size < 1:
            parser.error("Invalid GPU limits or group size")
        primary, secondary = groups_for_lanes(len(work), args.primary_limit,
                                             args.secondary_limit, args.group_size)
        plan = dict(config_key=digest(cfg), groups=primary+secondary)
        args.plan.write_text(json.dumps(plan))
        print(len(work), len(primary), len(secondary))
    else:
        plan = json.loads(args.plan.read_text())
        if plan["config_key"] != digest(cfg):
            raise ValueError("Configuration does not match the saved group plan")
        indices = plan["groups"][args.index]
        print(f"Conditions in this Slurm task: {indices}", flush=True)
        for index in indices:
            with exclusive_run(args.out / "conditions" / f"{index:04d}" / ".lock"):
                run(args, cfg, index, work[index])
