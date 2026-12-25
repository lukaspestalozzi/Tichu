"""Trains the move network step by step: self-play, training, a duel.

Step k plays rounds with the player of step k (the heuristic bot at step 0,
then the network of the step before), labels the moves, trains the next
network on these labels and lets it play a duel against the player it
learned from. Each network is one step better than its player, if the duel
says so. See README.md.

    python tools/train/loop.py --work runs/a --steps 5 --rounds 200000

The run can be stopped and started again: a step whose weight file is
there is not done again.
"""

import argparse
import os
import re
import shutil
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))


def run(command, log=None):
    print("$ " + " ".join(command), flush=True)
    process = subprocess.Popen(command, stdout=subprocess.PIPE,
                               stderr=subprocess.STDOUT, text=True)
    lines = []
    for line in process.stdout:
        sys.stdout.write(line)
        sys.stdout.flush()
        lines.append(line)
        if log:
            log.write(line)
            log.flush()
    if process.wait() != 0:
        sys.exit(f"failed: {' '.join(command)}")
    return "".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--work", required=True, help="directory of the run")
    parser.add_argument("--steps", type=int, default=3)
    parser.add_argument("--rounds", type=int, default=200_000,
                        help="rounds of self-play of one step")
    parser.add_argument("--jobs", type=int, default=os.cpu_count())
    parser.add_argument("--epsilon", type=float, default=0.05)
    parser.add_argument("--label-share", type=float, default=0.25)
    parser.add_argument("--width", type=int, default=256)
    parser.add_argument("--layers", type=int, default=3)
    parser.add_argument("--epochs", type=float, default=1.2)
    parser.add_argument("--batch", type=int, default=4096)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--margin", type=float, default=10,
                        help="points that a move must be worth more than the "
                        "move of the heuristic bot before a network plays it")
    parser.add_argument("--duel-deals", type=int, default=4000)
    parser.add_argument("--keep-data", action="store_true",
                        help="do not delete the data of a finished step")
    args = parser.parse_args()

    work = os.path.abspath(args.work)
    os.makedirs(os.path.join(work, "bin"), exist_ok=True)
    tools = {}
    for tool in ("selfplay", "duel"):
        tools[tool] = os.path.join(work, "bin", tool)
        run(["dart", "compile", "exe",
             os.path.join(REPO, "packages", "tichu_bots", "tool", tool + ".dart"),
             "-o", tools[tool]])

    with open(os.path.join(work, "log.txt"), "a") as log:
        for step in range(args.steps):
            player = os.path.join(work, f"model_{step}.bin")
            learner = os.path.join(work, f"model_{step + 1}.bin")
            if os.path.exists(learner):
                continue
            data = os.path.join(work, f"data_{step}")
            done = os.path.join(data, "done")
            if not os.path.exists(done):
                shutil.rmtree(data, ignore_errors=True)
                per_shard = 500
                shards = -(-args.rounds // (per_shard * args.jobs))
                command = [tools["selfplay"], "--out-dir", data,
                           "--shards", str(shards), "--rounds", str(per_shard),
                           "--jobs", str(args.jobs), "--tuned",
                           "--seed", str(1 + step * 1_000_000_000),
                           "--epsilon", str(args.epsilon),
                           "--label-share", str(args.label_share)]
                if step > 0:
                    command += ["--weights", player,
                                "--margin", str(args.margin)]
                run(command, log)
                open(done, "w").close()
            # The next network starts from the weights of its player.
            draft = os.path.join(work, f"draft_{step + 1}.bin")
            if step > 0 and not os.path.exists(draft + ".pt"):
                shutil.copy(player + ".pt", draft + ".pt")
            run([sys.executable, os.path.join(HERE, "train.py"),
                 "--data", data, "--out", draft,
                 "--width", str(args.width), "--layers", str(args.layers),
                 "--epochs", str(args.epochs), "--batch", str(args.batch),
                 "--lr", str(args.lr), "--decay"], log)
            margin = f"neural:{args.margin:g}"
            before = f"{margin}@{player}" if step > 0 else "heuristic@tuned"
            text = run([tools["duel"], f"{margin}@{draft}", before,
                        "--rounds", str(args.duel_deals),
                        "--seed", str(2_000_000_000 + step * 1_000_000),
                        "--jobs", str(args.jobs)], log)
            match = re.search(r"A less B: (-?[0-9.]+) ± ([0-9.]+)", text)
            gain, error = float(match.group(1)), float(match.group(2))
            line = (f"step {step + 1}: {gain:+.1f} ± {error:.1f} points a "
                    f"round against {before}\n")
            log.write(line)
            print(line, flush=True)
            os.replace(draft, learner)
            os.replace(draft + ".pt", learner + ".pt")
            if not args.keep_data:
                shutil.rmtree(data, ignore_errors=True)
            if gain < 2 * error:
                print("No clear gain in this step: the run stops here. More "
                      "rounds per step or a larger network may help.")
                break


if __name__ == "__main__":
    main()
