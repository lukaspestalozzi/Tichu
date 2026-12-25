"""Trains the move network of the Tichu bots.

The network reads a seat view and one move of its seat as bits and gives the
score of the round that it expects for the team of the seat less the score
of the other team, in hundreds of points. The data files come from
`packages/tichu_bots/tool/selfplay.dart`, which also describes their format.
The weight file is read by `packages/tichu_bots/lib/src/neural/move_net.dart`.

Two ways to run it:

    # One pass over the files that are there (pretraining).
    python train.py --data data --out model.bin --epochs 3

    # Beside a running self-play: train on the newest samples, write the
    # weights, look for new files, and so on until stopped.
    python train.py --data data --out model.bin --watch

See README.md.
"""

import argparse
import glob
import math
import os
import struct
import time

import numpy as np
import torch
from torch import nn

LAYOUT_VERSION = 3
STATE_BITS = 1004
ACTION_BITS = 280
BITS = STATE_BITS + ACTION_BITS
BIT_BYTES = (BITS + 7) // 8
SAMPLE_BYTES = BIT_BYTES + 2
# The offsets of the blocks of 56 card bits, as in `Features.cardBlocks`.
CARD_BLOCKS = [0, 56, 112, 168, 224, 280, 336, 392, 448, 504, 560, 616, 672,
               STATE_BITS + 8, STATE_BITS + 134]


def read_samples(path):
    """The samples of one data file as an array of bytes, one row each."""
    with open(path, "rb") as file:
        header = file.read(20)
        magic, version, state, action, size = struct.unpack("<4siiii", header)
        if (magic, version, state, action, size) != (
                b"TQD1", LAYOUT_VERSION, STATE_BITS, ACTION_BITS, SAMPLE_BYTES):
            raise ValueError(f"{path}: another kind of file or another layout")
        data = np.frombuffer(file.read(), dtype=np.uint8)
    return data[: len(data) // SAMPLE_BYTES * SAMPLE_BYTES].reshape(
        -1, SAMPLE_BYTES)


class MoveNet(nn.Module):
    def __init__(self, width, layers):
        super().__init__()
        self.width = width
        self.layers = layers
        parts = [nn.Linear(BITS, width), nn.ReLU()]
        for _ in range(layers - 1):
            parts += [nn.Linear(width, width), nn.ReLU()]
        parts.append(nn.Linear(width, 1))
        self.stack = nn.Sequential(*parts)

    def forward(self, bits):
        return self.stack(bits).squeeze(-1)


def export(model, path):
    """Writes the weights in the format of `MoveNet.fromBytes`."""
    linear = [m for m in model.stack if isinstance(m, nn.Linear)]
    with open(path + ".tmp", "wb") as file:
        file.write(b"TQN1")
        file.write(struct.pack("<iiiii", LAYOUT_VERSION, STATE_BITS,
                               ACTION_BITS, model.width, model.layers))

        def put(tensor):
            file.write(tensor.detach().cpu().numpy().astype("<f4").tobytes())

        # The first layer by input bit, every other layer by output.
        put(linear[0].weight.t().contiguous())
        put(linear[0].bias)
        for layer in linear[1:-1]:
            put(layer.weight)
            put(layer.bias)
        put(linear[-1].weight.reshape(-1))
        put(linear[-1].bias)
    os.replace(path + ".tmp", path)


def suit_orders(device):
    """For each of the 24 orders of the 4 suits, the source bit of each bit."""
    import itertools
    orders = []
    for order in itertools.permutations(range(4)):
        index = np.arange(BITS)
        for block in CARD_BLOCKS:
            for rank in range(13):
                for suit in range(4):
                    index[block + rank * 4 + suit] = block + rank * 4 + order[suit]
        orders.append(index)
    return torch.tensor(np.stack(orders), device=device)


class Batches:
    """Turns rows of sample bytes on the device into bits and targets."""

    def __init__(self, device):
        self.device = device
        self.shifts = torch.arange(8, device=device, dtype=torch.uint8)
        self.orders = suit_orders(device)

    def unpack(self, rows, turn_suits):
        bits = ((rows[:, :BIT_BYTES].unsqueeze(-1) >> self.shifts) & 1)
        bits = bits.reshape(rows.shape[0], -1)[:, :BITS]
        if turn_suits:
            # The suits mean nothing in Tichu: every batch sees them in
            # another order, which gives 24 times the data.
            order = self.orders[torch.randint(24, (1,), device=self.device)[0]]
            bits = bits[:, order]
        low = rows[:, BIT_BYTES].to(torch.int16)
        high = rows[:, BIT_BYTES + 1].to(torch.int8).to(torch.int16)
        target = (low + high * 256).to(torch.float32) / 100
        return bits.to(torch.float32), target


def evaluate(model, batches, rows, batch_size):
    model.eval()
    total = 0.0
    with torch.no_grad():
        for start in range(0, rows.shape[0], batch_size):
            bits, target = batches.unpack(rows[start:start + batch_size], False)
            total += ((model(bits) - target) ** 2).sum().item()
    model.train()
    return total / max(1, rows.shape[0])


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--data", required=True, help="directory of .tqd files")
    parser.add_argument("--out", required=True, help="weight file to write")
    parser.add_argument("--checkpoint", help="training state, to go on later "
                        "(default: <out>.pt)")
    parser.add_argument("--width", type=int, default=256)
    parser.add_argument("--layers", type=int, default=3)
    parser.add_argument("--batch", type=int, default=4096)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--epochs", type=float, default=1.0,
                        help="passes over the data, without --watch")
    parser.add_argument("--decay", action="store_true",
                        help="without --watch: the learning rate falls to "
                        "a twentieth over the training, along a cosine")
    parser.add_argument("--chunk", type=int, default=40_000_000,
                        help="samples in the memory at one time, without "
                        "--watch")
    parser.add_argument("--watch", action="store_true",
                        help="train beside a running self-play")
    parser.add_argument("--window", type=int, default=20_000_000,
                        help="--watch: train on this many newest samples")
    parser.add_argument("--cycle-steps", type=int, default=2000,
                        help="--watch: steps between two weight files")
    parser.add_argument("--keep-files", type=int, default=0,
                        help="--watch: keep this many newest data files and "
                        "delete older ones (0: delete none)")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available()
                        else "cpu")
    args = parser.parse_args()
    if args.width % 4:
        parser.error("--width must be a multiple of 4")
    checkpoint = args.checkpoint or args.out + ".pt"
    device = torch.device(args.device)
    model = MoveNet(args.width, args.layers).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    steps = 0
    if os.path.exists(checkpoint):
        state = torch.load(checkpoint, map_location=device)
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        steps = state["steps"]
        print(f"going on from {checkpoint} at step {steps}", flush=True)
    batches = Batches(device)

    def save():
        export(model, args.out)
        torch.save({"model": model.state_dict(),
                    "optimizer": optimizer.state_dict(), "steps": steps},
                   checkpoint + ".tmp")
        os.replace(checkpoint + ".tmp", checkpoint)

    def load(paths):
        # One array for all files: the data of a long run fills the memory
        # only one time.
        counts = [(os.path.getsize(path) - 20) // SAMPLE_BYTES
                  for path in paths]
        rows = np.empty((sum(counts), SAMPLE_BYTES), dtype=np.uint8)
        start = 0
        for path, count in zip(paths, counts):
            rows[start:start + count] = read_samples(path)[:count]
            start += count
        return torch.from_numpy(rows).to(device)

    # The first step and the number of steps of a training with --decay.
    decay_from, decay_steps = steps, 0

    def train(rows, count):
        nonlocal steps
        total = 0.0
        for _ in range(count):
            if decay_steps:
                done = min(1.0, (steps - decay_from) / decay_steps)
                rate = args.lr * (0.05 + 0.475 * (1 + math.cos(math.pi * done)))
                for group in optimizer.param_groups:
                    group["lr"] = rate
            index = torch.randint(rows.shape[0], (args.batch,), device=device)
            bits, target = batches.unpack(rows[index], True)
            loss = ((model(bits) - target) ** 2).mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            total += loss.item()
            steps += 1
        return total / max(1, count)

    def files():
        return sorted(glob.glob(os.path.join(args.data, "*.tqd")),
                      key=os.path.getmtime)

    if not args.watch:
        paths = files()
        # One file in every 20 is not trained on.
        if len(paths) >= 20:
            held = load(paths[::20][:10])
            paths = [p for i, p in enumerate(paths) if i % 20]
        else:
            held = None
        # The files are read in parts that fit the memory; each pass over
        # the data takes the parts in a new order.
        sizes = {p: (os.path.getsize(p) - 20) // SAMPLE_BYTES for p in paths}
        total = sum(sizes.values())
        if args.decay:
            decay_steps = int(args.epochs * total / args.batch)
        passes = int(np.ceil(args.epochs))
        generator = np.random.default_rng(steps)
        first = True
        for number in range(passes):
            order = [paths[i] for i in generator.permutation(len(paths))]
            share = min(1.0, args.epochs - number)
            while order:
                part, samples = [], 0
                while order and (not part or
                                 samples + sizes[order[0]] <= args.chunk):
                    samples += sizes[order[0]]
                    part.append(order.pop(0))
                rows = load(part)
                if held is None:
                    held = rows[-len(rows) // 20:]
                    rows = rows[: -len(rows) // 20]
                if first:
                    target = batches.unpack(held[:200_000], False)[1]
                    print(f"{total} samples in {len(paths)} files, "
                          f"{held.shape[0]} held back, variance of the "
                          f"target {target.var().item():.4f}", flush=True)
                    first = False
                count = int(share * rows.shape[0] / args.batch)
                done = 0
                while done < count:
                    block = min(1000, count - done)
                    started = time.time()
                    loss = train(rows, block)
                    done += block
                    print(f"step {steps}: loss {loss:.4f}, held back "
                          f"{evaluate(model, batches, held[:500_000], 16384):.4f}"
                          f", {block / (time.time() - started):.0f} steps/s",
                          flush=True)
                    save()
                del rows
        return

    while True:
        paths = files()
        if not paths:
            time.sleep(5)
            continue
        chosen, samples = [], 0
        for path in reversed(paths):
            chosen.append(path)
            samples += (os.path.getsize(path) - 20) // SAMPLE_BYTES
            if samples >= args.window:
                break
        rows = load(chosen)
        started = time.time()
        loss = train(rows, args.cycle_steps)
        save()
        print(f"step {steps}: loss {loss:.4f} on {rows.shape[0]} samples of "
              f"{len(chosen)} files, "
              f"{args.cycle_steps / (time.time() - started):.0f} steps/s",
              flush=True)
        if args.keep_files:
            for path in paths[: -args.keep_files]:
                os.remove(path)


if __name__ == "__main__":
    main()
