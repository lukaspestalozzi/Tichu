# Training the move network

This folder trains a neural network that tells a Tichu bot how good each of its moves is. The training runs on a PC with a GPU. The result is one weight file that the bots read in pure Dart, also on a phone.

Status: experiment. No bot of the app uses a network yet.

## The idea

The rule bot (`HeuristicBot`) plays a whole round in under a millisecond, and the engine can replay a round from any position. That gives cheap and exact labels:

1. Four copies of a player play a round. The first player is the rule bot.
2. At some decisions the generator tries every move the seat has. For each one it plays the round to its end with the real cards, the player in all four seats. The label of a move is how many points it wins or loses compared with the move of the rule bot.
3. The network sees only what the seat sees (its cards, the played cards, the calls and so on) plus one move, and learns to predict the label. Because it never sees the other hands, it learns the mean over all hands the others may hold. That is what a Monte Carlo search estimates with many deals, but the network answers in well under a millisecond.
4. The network bot plays the rule bot's move unless the network values another move at least a margin higher (10 points by default). So it is the rule bot plus the changes the network is sure of, and one step better than the player it learned from. That bot is the player of the next step.

Steps 1 to 4 repeat. It is the loop of AlphaZero (play, learn from the result of a lookahead, play better), with a one-move lookahead on the real deal in place of a tree search.

## What you need

- The Flutter SDK (for `dart`), the version in `.github/workflows/ci.yml`.
- Python 3.10 or newer with PyTorch. For an NVIDIA GPU install the CUDA build from pytorch.org.
- `flutter pub get` once in the repository root.

## Run it

From the repository root:

```sh
python tools/train/loop.py --work runs/a --steps 5 --rounds 200000
```

Each step

- plays `--rounds` rounds of self-play on all CPU cores (`selfplay.dart`),
- trains the next network on the GPU (`train.py`),
- plays a duel of the new network against its player and writes the result to `runs/a/log.txt`.

The run stops when a step shows no clear gain. It can be stopped and started again with the same command. The weight files are `runs/a/model_1.bin`, `model_2.bin` and so on.

Useful options, see `python tools/train/loop.py --help`:

| Option | Default | Meaning |
| --- | --- | --- |
| `--rounds` | 200000 | Rounds of self-play of one step. More rounds give more labels. |
| `--width`, `--layers` | 256, 3 | Size of the network. A larger one learns more and plays slower. |
| `--epochs` | 1.2 | Passes over the data of a step. More passes made the network worse: after the first pass it starts to learn the noise of the labels. |
| `--margin` | 10 | Points a move must be worth more than the rule bot's move before the network bot plays it. |
| `--jobs` | all cores | Processes of the self-play and of the duel. |

## Measure a network

```sh
dart compile exe packages/tichu_bots/tool/duel.dart -o duel
./duel neural:10@runs/a/model_3.bin heuristic@tuned --rounds 4000
./duel neural:10@runs/a/model_3.bin expert:200:heg --rounds 400
```

The duel plays each deal twice with the bots in swapped seats and prints the mean score difference of a round with its standard error. The number after `neural:` is the margin in points.

First result (24 December 2026, 8.5 million labels from the rule bot, network 256 x 3, a few minutes of training on a CPU): the network bot beats the tuned rule bot by 5.6 ± 1.1 points a round with no search at all.

## Put a network into the app

The level "Expert" of the app plays with one network, and the bots package holds it as Dart code. A bot is built from its specification alone, so it cannot load a file at run time. To swap in a newer network:

1. Measure it first, inside the expert bot and against the network it replaces: `./duel expert:80:hega@mixnet:80:<new>.bin expert:80:hega@mixnet:80:<old>.bin --rounds 800`, or the same pair as a line in `packages/tichu_bots/tool/lab.txt`. A gain without search can shrink to nothing inside the search.
2. Commit the weight file under `tools/train/models/`.
3. From the repository root run `dart run packages/tichu_bots/tool/embed_net.dart tools/train/models/<new>.bin`. It rewrites `packages/tichu_bots/lib/src/neural/trained_net.g.dart`.
4. Run the tests of the bots package. `test/expert_level_test.dart` fails when the Dart file and the weight file differ.

The tool refuses a weight file with another feature layout than the code (`Features.layoutVersion`).

## The files

- `packages/tichu_bots/lib/src/neural/features.dart`: how a view and a move become bits.
- `packages/tichu_bots/lib/src/neural/move_net.dart`: the network in Dart and the format of the weight file.
- `packages/tichu_bots/lib/src/neural/neural_bot.dart`: the bot that plays by the network.
- `packages/tichu_bots/lib/src/neural/trained_net.g.dart`: the network of the app's level "Expert", written by `packages/tichu_bots/tool/embed_net.dart`.
- `packages/tichu_bots/lib/src/expert_bot.dart`: the search that uses the network (`ExpertBot.trained`).
- `packages/tichu_bots/tool/selfplay.dart`: the generator and the format of the data files.
- `tools/train/train.py`: the training. It turns the four suits in a random order for each batch, because the suits mean nothing in Tichu.
- `tools/train/loop.py`: the steps.

## Limits today

- The network does not choose the exchange cards or the wish of the Mah Jong. The rule bot does.
- A Tichu call comes at the call request before the exchange or at a turn, not between the turns.
- The label of a move comes from one continuation with the player in every seat. A step can only learn what a one-move change wins against that player.
