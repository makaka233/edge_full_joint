"""Project entry point for Agent-D training and offline request accounting."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess



def main(argv=None):
    import sys
    entry = sys.argv[1:] if argv is None else argv
    if entry and entry[0] == "physical228":
        from training.physical228 import main as physical228
        return physical228(entry[1:])
    if entry and entry[0] == "physical221":
        from training.physical221 import main as physical221
        return physical221(entry[1:])
    if entry and entry[0] == "physical208":
        from training.physical208 import main as physical208
        return physical208(entry[1:])
    if entry and entry[0] == "physical207":
        from training.physical207 import main as physical207
        return physical207(entry[1:])
    if entry and entry[0] == "agent204":
        from training.run204 import main as agent204
        return agent204(entry[1:])
    if entry and entry[0] == "physical203":
        from training.physical203 import main as physical203
        return physical203(entry[1:])
    if entry and entry[0] == "physical202":
        from training.physical201 import main as physical202
        return physical202(entry[1:],subscribers=True)
    if entry and entry[0] == "physical201":
        from training.physical201 import main as physical201
        return physical201(entry[1:])
    if entry and entry[0] == "physical200":
        from training.physical200 import main as physical200
        return physical200(entry[1:])
    if entry and entry[0] == "physical199":
        from training.physical199 import main as physical199
        return physical199(entry[1:])
    if entry and entry[0] == "study196":
        from training.run196 import main as study196
        return study196(entry[1:])
    if entry and entry[0] == "study195":
        from training.run195 import main as study195
        return study195(entry[1:])
    if entry and entry[0] == "study192":
        if entry[1:2] == ["quartet"]:
            from training.quartet192 import main as quartet192
            return quartet192(entry[2:])
        if entry[1:2] == ["relapse"]:
            from training.relapse192 import main as relapse192
            return relapse192(entry[2:])
        if entry[1:2] == ["obligation"]:
            from training.obligation192 import main as obligation192
            return obligation192(entry[2:])
        if entry[1:2] == ["stall"]:
            from training.stall192 import main as stall192
            return stall192(entry[2:])
        if entry[1:2] == ["four"]:
            from training.four192 import main as four192
            return four192(entry[2:])
        if entry[1:2] == ["calibration"]:
            from training.calibration192 import main as calibration192
            return calibration192(entry[2:])
        if entry[1:2] == ["dayshift"]:
            from training.dayshift192 import main as dayshift192
            return dayshift192(entry[2:])
        if entry[1:2] == ["chain"]:
            from training.chain192 import main as chain192
            return chain192(entry[2:])
        if entry[1:2] == ["jointlearn"]:
            from training.jointlearn192 import main as jointlearn192
            return jointlearn192(entry[2:])
        if entry[1:2] == ["aftershock"]:
            from training.aftershock192 import main as aftershock192
            return aftershock192(entry[2:])
        if entry[1:2] == ["cube"]:
            from training.cube192 import main as cube192
            return cube192(entry[2:])
        if entry[1:2] == ["jointclock"]:
            from training.jointclock192 import main as jointclock192
            return jointclock192(entry[2:])
        if entry[1:2] == ["loginchannels"]:
            from training.loginchannels192 import main as loginchannels192
            return loginchannels192(entry[2:])
        if entry[1:2] == ["persistlogin"]:
            from training.persistlogin192 import main as persistlogin192
            return persistlogin192(entry[2:])
        if entry[1:2] == ["loginlinear"]:
            from training.loginlinear192 import main as loginlinear192
            return loginlinear192(entry[2:])
        if entry[1:2] == ["neteffect"]:
            from training.neteffect192 import main as neteffect192
            return neteffect192(entry[2:])
        if entry[1:2] == ["groupmass"]:
            from training.groupmass192 import main as groupmass192
            return groupmass192(entry[2:])
        if entry[1:2] == ["complement"]:
            from training.complement192 import main as complement192
            return complement192(entry[2:])
        if entry[1:2] == ["stopcase"]:
            from training.stopcase192 import main as stopcase192
            return stopcase192(entry[2:])
        if entry[1:2] == ["category"]:
            from training.category192 import main as category192
            return category192(entry[2:])
        if entry[1:2] == ["laterow"]:
            from training.laterow192 import main as laterow192
            return laterow192(entry[2:])
        if entry[1:2] == ["eventmeter"]:
            from training.eventmeter192 import main as eventmeter192
            return eventmeter192(entry[2:])
        if entry[1:2] == ["rowtest"]:
            from training.rowtest192 import main as rowtest192
            return rowtest192(entry[2:])
        if entry[1:2] == ["weighttest"]:
            from training.weighttest192 import main as weighttest192
            return weighttest192(entry[2:])
        if entry[1:2] == ["interrupt"]:
            from training.interrupt192 import main as interrupt192
            return interrupt192(entry[2:])
        if entry[1:2] == ["terminal"]:
            from training.terminal192 import main as terminal192
            return terminal192(entry[2:])
        if entry[1:2] == ["persist"]:
            from training.persist192 import main as persist192
            return persist192(entry[2:])
        if entry[1:2] == ["hold"]:
            from training.hold192 import main as hold192
            return hold192(entry[2:])
        if entry[1:2] == ["plain"]:
            from training.plain192 import main as plain192
            return plain192(entry[2:])
        if entry[1:2] == ["geometry"]:
            from training.geometry192 import main as geometry192
            return geometry192(entry[2:])
        if entry[1:2] == ["stagebalance"]:
            from training.stagebalance192 import main as stagebalance192
            return stagebalance192(entry[2:])
        if entry[1:2] == ["rowmass"]:
            from training.rowmass192 import main as rowmass192
            return rowmass192(entry[2:])
        if entry[1:2] == ["retain"]:
            from training.retain192 import main as retain192
            return retain192(entry[2:])
        if entry[1:2] == ["crossnoise"]:
            from training.crossnoise192 import main as crossnoise192
            return crossnoise192(entry[2:])
        if entry[1:2] == ["admission"]:
            from training.admission192 import main as admission192
            return admission192(entry[2:])
        if entry[1:2] == ["session"]:
            from training.session192 import main as session192
            return session192(entry[2:])
        if entry[1:2] == ["origin"]:
            from training.origin192 import main as origin192
            return origin192(entry[2:])
        if entry[1:2] == ["wire"]:
            from training.wire192 import main as wire192
            return wire192(entry[2:])
        if entry[1:2] == ["transfer"]:
            from training.transfer192 import main as transfer192
            return transfer192(entry[2:])
        if entry[1:2] == ["compact"]:
            from training.compact192 import main as compact192
            return compact192(entry[2:])
        if entry[1:2] == ["crosscheck"]:
            from training.crosscheck192 import main as crosscheck192
            return crosscheck192(entry[2:])
        if entry[1:2] == ["dependence"]:
            from training.dependence192 import main as dependence192
            return dependence192(entry[2:])
        if entry[1:2] == ["dispatch"]:
            from training.dispatch192 import main as dispatch192
            return dispatch192(entry[2:])
        if entry[1:2] == ["impact"]:
            from training.impact192 import main as impact192
            return impact192(entry[2:])
        if entry[1:2] == ["ensemble"]:
            from training.ensemble192 import main as ensemble192
            return ensemble192(entry[2:])
        if entry[1:2] == ["bracket"]:
            from training.bracket192 import main as bracket192
            return bracket192(entry[2:])
        if entry[1:2] == ["observe"]:
            from training.observe192 import main as observe192
            return observe192(entry[2:])
        if entry[1:2] == ["field"]:
            from training.field192 import main as field192
            return field192(entry[2:])
        if entry[1:2] == ["controls"]:
            from training.controls192 import main as controls192
            return controls192(entry[2:])
        from training.run192 import main as study192
        return study192(entry[1:])
    if entry and entry[0] == "verify190":
        from training.verify190 import main as verify190
        return verify190(entry[1:])
    if entry and entry[0] in ("train188", "verify188"):
        from training.run188 import main as launch188
        return launch188(entry)
    if entry and entry[0] == "evaluate188":
        from training.eval188 import main as evaluate188
        return evaluate188(entry)
    if entry and entry[0] in ("train187", "verify187"):
        from training.run187 import main as launch187
        return launch187(entry)
    if entry and entry[0] == "evaluate187":
        from training.eval187 import main as evaluate187
        return evaluate187(entry)
    if entry and entry[0] in ("train186", "verify186"):
        from training.run186 import main as launch186
        return launch186(entry)
    if entry and entry[0] == "evaluate186":
        from training.eval186 import main as evaluate186
        return evaluate186(entry)
    if entry and entry[0] in ("train185", "verify185"):
        from training.run185 import main as launch185
        return launch185(entry)
    if entry and entry[0] == "evaluate185":
        from training.eval185 import main as evaluate185
        return evaluate185(entry)
    if entry and entry[0] in ("train184", "verify184"):
        from training.run184 import main as launch184
        return launch184(entry)
    if entry and entry[0] == "evaluate184":
        from training.eval184 import main as evaluate184
        return evaluate184(entry)
    if entry and entry[0] in ("train183", "verify183"):
        from training.run183 import main as launch183
        return launch183(entry)
    if entry and entry[0] == "evaluate183":
        from training.eval183 import main as evaluate183
        return evaluate183(entry)
    if entry and entry[0] in ("train182", "verify182"):
        from training.run182 import main as launch182
        return launch182(entry)
    if entry and entry[0] == "evaluate182":
        from training.eval182 import main as evaluate182
        return evaluate182(entry)
    if entry and entry[0] in ("train181", "verify181", "evaluate181"):
        from training.run181 import main as launch181
        return launch181(entry)
    if entry and entry[0] in ("train180", "verify180", "evaluate180"):
        from training.run180 import main as launch180
        return launch180(entry)
    if entry and entry[0] in ("train179", "verify179", "evaluate179", "study179"):
        from training.run179 import main as launch179
        return launch179(entry)
    if entry and entry[0] in ("train178", "verify178", "evaluate178"):
        from training.run178 import main as launch178
        return launch178(entry)
    # Keep the new deployment study independent of the retired training stacks.
    if entry and entry[0] in ("joint177", "verify177", "evaluate177"):
        from training.joint177 import main as launch177
        return launch177(entry)
    parser = argparse.ArgumentParser(
        prog="python -B -m training.deployment",
        description="Agent-D deployment training and physical accounting.",
    )
    commands = parser.add_subparsers(dest="command")
    from training.joint174 import add_commands
    add_commands(commands)
    from training.joint175 import add_commands as add_175
    add_175(commands)
    from training.joint176 import add_commands as add_176
    add_176(commands)
    audit = commands.add_parser("accounting", help="check request conservation in a recorded JSON file")
    audit.add_argument("--input", type=Path, required=True)
    for name, label in (("train", "fresh 168-period training"),
                        ("check", "isolated two-period mechanism test")):
        sub = commands.add_parser(name, help=label)
        sub.add_argument("--run", required=True, help="unique ID within REBUILD173")
        sub.add_argument("--threads", type=int, default=4)
        if name == "train":
            sub.add_argument("--seed", type=int, default=17301)
            sub.add_argument("--tasks", type=int, default=2)
            sub.add_argument("--resume-after", type=int, metavar="N",
                             help="restore settled task N of this run, --tasks is cumulative")
            sub.add_argument("--verify-only", action="store_true",
                             help="reproduce the last saved update offline, without training")
    args = parser.parse_args(argv)
    if args.command is None:
        parser.print_help()
        return
    if args.command in ("joint176","verify176","evaluate176"):
        from training.joint176 import run
        return run(args)
    if args.command in ("joint175", "verify175", "evaluate175"):
        from training.joint175 import run
        return run(args)
    if args.command in ("joint174", "evaluate174", "verify174"):
        from training.joint174 import run
        return run(args)
    if args.command in ("train", "check"):
        from training.agentd import run_training
        return run_training(args)
    from training.deployment_feedback import population_accounting
    raw = args.input.read_bytes()
    result = population_accounting(json.loads(raw)["rows"])
    revision = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=Path(__file__).resolve().parents[1], text=True
    ).strip()
    result.update(input=str(args.input), input_sha256=hashlib.sha256(raw).hexdigest(),
                  audit_commit=revision)
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
