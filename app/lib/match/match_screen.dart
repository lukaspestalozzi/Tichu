import 'dart:math' as math;

import 'package:material_ui/material_ui.dart' hide Card;
import 'package:tichu_engine/tichu_engine.dart';
import 'package:tichu_table/tichu_table.dart' show GameSession;

import '../l10n/app_localizations.dart';
import 'card_face.dart';
import 'hand_row.dart';
import 'match_controller.dart';
import 'memory_helper.dart';
import 'result_view.dart';
import 'seat_panel.dart';
import 'styles.dart';
import 'table_plays.dart';
import 'texts.dart';

/// The table of one match, in landscape: the seat on the left, the partner
/// at the top, the seat on the right, the last play of each seat in front
/// of that seat and the hand of the player in one row at the bottom. The
/// score line opens the memory helper: the finished tricks of the round.
///
/// The screen reads the view of [session] and sends each move of the player
/// to it (AD-6). It never calls `apply` of the rules engine. The screen
/// owns the session and disposes it.
class MatchScreen extends StatefulWidget {
  const MatchScreen({super.key, required this.session});

  final GameSession session;

  @override
  State<MatchScreen> createState() => _MatchScreenState();
}

class _MatchScreenState extends State<MatchScreen> {
  late final MatchController _controller = MatchController(widget.session);

  @override
  void dispose() {
    _controller.dispose();
    widget.session.dispose();
    super.dispose();
  }

  /// Back to the home screen, with no question: the app has saved the
  /// match, and the home screen offers to continue it (E01-REQ-38). The
  /// back button of the phone does the same. The screen leaves the tree
  /// and disposes the session.
  void _leave() => Navigator.of(context).pop();

  /// Plays the selected cards. Asks first for what the legal moves leave
  /// open: the reading of the Phoenix and the wish.
  Future<void> _play() async {
    final choice = _controller.playChoice();
    int? phoenixAs;
    int? wish;
    if (choice.hasTwoReadings) {
      final lower = await _askPhoenix(choice);
      if (lower == null) return;
      if (lower) phoenixAs = choice.lowerPhoenixRank;
    }
    if (choice.canWish) {
      if (!mounted) return;
      final wished = await _askWish();
      if (wished == null) return;
      if (wished != _noWish) wish = wished;
    }
    await _controller.play(phoenixAs: phoenixAs, wish: wish);
  }

  /// True for the lower reading, false for the higher one, null when the
  /// player closed the question.
  Future<bool?> _askPhoenix(PlayChoice choice) => showDialog<bool>(
    context: context,
    builder: (context) {
      final l10n = AppLocalizations.of(context);
      return AlertDialog(
        title: Text(l10n.phoenixTitle),
        actions: [
          OutlinedButton(
            key: const Key('phoenix-lower'),
            onPressed: () => Navigator.of(context).pop(true),
            child: Text(
              l10n.phoenixAs(rankText(l10n, choice.lowerPhoenixRank!)),
            ),
          ),
          // The higher reading is the default (rules: the higher reading
          // counts when the player names none).
          FilledButton(
            key: const Key('phoenix-higher'),
            autofocus: true,
            onPressed: () => Navigator.of(context).pop(false),
            child: Text(
              l10n.phoenixAs(rankText(l10n, choice.higherPhoenixRank!)),
            ),
          ),
        ],
      );
    },
  );

  static const int _noWish = 0;

  /// The wished rank, [_noWish], or null when the player closed the
  /// question.
  Future<int?> _askWish() => showDialog<int>(
    context: context,
    builder: (context) {
      final l10n = AppLocalizations.of(context);
      return AlertDialog(
        // A phone in landscape is low: the dialog uses most of its height,
        // and the 13 ranks lie in 2 rows.
        insetPadding: const EdgeInsets.symmetric(horizontal: 24, vertical: 12),
        title: Text(l10n.wishTitle),
        content: SizedBox(
          width: 420,
          child: SingleChildScrollView(
            child: Wrap(
              spacing: 6,
              runSpacing: 6,
              children: [
                for (var rank = 2; rank <= Card.aceRank; rank++)
                  SizedBox(
                    width: 54,
                    child: OutlinedButton(
                      key: Key('wish-$rank'),
                      style: OutlinedButton.styleFrom(padding: EdgeInsets.zero),
                      onPressed: () => Navigator.of(context).pop(rank),
                      child: Text(rankText(l10n, rank)),
                    ),
                  ),
              ],
            ),
          ),
        ),
        actions: [
          FilledButton(
            key: const Key('wish-none'),
            onPressed: () => Navigator.of(context).pop(_noWish),
            child: Text(l10n.noWish),
          ),
        ],
      );
    },
  );

  @override
  Widget build(BuildContext context) {
    return MediaQuery.withClampedTextScaling(
      maxScaleFactor: 1.15,
      child: Scaffold(
        body: SafeArea(
          child: ListenableBuilder(
            listenable: _controller,
            builder: (context, _) {
              final phase = _controller.view.phase;
              final ended = phase == Phase.roundEnd || phase == Phase.matchEnd;
              return Column(
                crossAxisAlignment: CrossAxisAlignment.stretch,
                children: [
                  _ScoreLine(controller: _controller, onLeave: _leave),
                  if (ended)
                    Expanded(
                      child: ResultView(
                        controller: _controller,
                        onHome: _leave,
                      ),
                    )
                  else ...[
                    Expanded(child: _TableArea(controller: _controller)),
                    _MessageLine(controller: _controller),
                    _ActionBar(controller: _controller, onPlay: _play),
                    HandRow(controller: _controller),
                  ],
                ],
              );
            },
          ),
        ),
      ),
    );
  }
}

// ---------------------------------------------------------------------------
// The score line

class _ScoreLine extends StatelessWidget {
  const _ScoreLine({required this.controller, required this.onLeave});

  final MatchController controller;
  final VoidCallback onLeave;

  @override
  Widget build(BuildContext context) {
    final l10n = AppLocalizations.of(context);
    final view = controller.view;
    final own = controller.ownTeam;
    final wish = view.wish;
    const gap = SizedBox(width: 16);
    return SizedBox(
      height: 30,
      child: Row(
        children: [
          IconButton(
            key: const Key('leave'),
            padding: EdgeInsets.zero,
            iconSize: 20,
            tooltip: l10n.leaveMatch,
            onPressed: onLeave,
            icon: const Icon(Icons.arrow_back),
          ),
          Expanded(
            child: FittedBox(
              fit: BoxFit.scaleDown,
              alignment: Alignment.centerLeft,
              child: Row(
                children: [
                  Text(
                    l10n.scoreTotals(view.totals[own], view.totals[1 - own]),
                    key: const Key('score-totals'),
                    style: strongText,
                  ),
                  gap,
                  Text(
                    l10n.scoreTarget(view.targetPoints),
                    key: const Key('score-target'),
                    style: smallText,
                  ),
                  gap,
                  Text(l10n.roundNumber(view.roundIndex + 1), style: smallText),
                  if (wish != null) ...[
                    gap,
                    Text(
                      l10n.openWish(rankText(l10n, wish)),
                      key: const Key('score-wish'),
                      style: strongText.copyWith(
                        color: Theme.of(context).colorScheme.error,
                      ),
                    ),
                  ],
                ],
              ),
            ),
          ),
          const SizedBox(width: 8),
          // The memory helper is always on: the switch for it comes with
          // the settings screen (E04).
          TextButton(
            key: const Key('tricks-button'),
            style: TextButton.styleFrom(
              padding: const EdgeInsets.symmetric(horizontal: 10),
              minimumSize: const Size(0, 28),
              tapTargetSize: MaterialTapTargetSize.shrinkWrap,
              // With the font of the theme: a button takes its text style
              // whole, not on top of the style around it.
              textStyle: Theme.of(context).textTheme.labelLarge
                  ?.merge(strongText),
            ),
            onPressed: () => showMemoryHelper(context, controller),
            child: Text(l10n.tricksButton(view.tricks.length)),
          ),
          const SizedBox(width: 4),
        ],
      ),
    );
  }
}

// ---------------------------------------------------------------------------
// The other seats and their plays in the open trick

class _TableArea extends StatelessWidget {
  const _TableArea({required this.controller});

  final MatchController controller;

  @override
  Widget build(BuildContext context) {
    return LayoutBuilder(
      builder: (context, constraints) {
        final side = (constraints.maxWidth * 0.2).clamp(110.0, 180.0);
        return Row(
          crossAxisAlignment: CrossAxisAlignment.stretch,
          children: [
            SizedBox(
              width: side,
              child: SeatPanel(controller: controller, position: 3),
            ),
            Expanded(
              child: Column(
                crossAxisAlignment: CrossAxisAlignment.stretch,
                children: [
                  SizedBox(
                    height: 50,
                    child: SeatPanel(
                      controller: controller,
                      position: 2,
                      wide: true,
                    ),
                  ),
                  Expanded(child: TablePlays(controller: controller)),
                ],
              ),
            ),
            SizedBox(
              width: side,
              child: SeatPanel(controller: controller, position: 1),
            ),
          ],
        );
      },
    );
  }
}

// ---------------------------------------------------------------------------
// The player: message, actions, hand

/// One line of text above the actions: the reason of a rejected move, what
/// the screen asks of the player, or what happened to the trick that has
/// just ended.
class _MessageLine extends StatelessWidget {
  const _MessageLine({required this.controller});

  final MatchController controller;

  @override
  Widget build(BuildContext context) {
    final l10n = AppLocalizations.of(context);
    final colors = Theme.of(context).colorScheme;
    final view = controller.view;
    final rejection = controller.rejection;
    final seat = controller.seat;

    Widget? text;
    if (controller.failure != null) {
      text = Text(
        l10n.matchFailed,
        key: const Key('failure'),
        style: strongText.copyWith(color: colors.error),
        maxLines: 2,
        overflow: TextOverflow.ellipsis,
        textAlign: TextAlign.center,
      );
    } else if (rejection != null) {
      text = Text(
        rejectReasonText(l10n, rejection),
        key: const Key('rejection'),
        style: strongText.copyWith(color: colors.error),
        maxLines: 2,
        overflow: TextOverflow.ellipsis,
        textAlign: TextAlign.center,
      );
    } else {
      final prompt = switch (view.phase) {
        Phase.grandTichu =>
          controller.canDecideGrandTichu
              ? l10n.grandTichuQuestion
              : l10n.waitingForOthers,
        Phase.exchange =>
          view.exchanged[seat] ? l10n.waitingForOthers : l10n.exchangePrompt,
        Phase.dragonGift =>
          controller.dragonTargets.isEmpty ? null : l10n.dragonPrompt,
        Phase.playing || Phase.roundEnd || Phase.matchEnd => null,
      };
      final afterTrick = afterTrickText(l10n, view, controller.positionOf);
      if (prompt != null) {
        text = Text(
          prompt,
          key: const Key('prompt'),
          style: strongText,
          maxLines: 2,
          overflow: TextOverflow.ellipsis,
          textAlign: TextAlign.center,
        );
      } else if (afterTrick != null) {
        text = Text(
          afterTrick,
          key: const Key('after-trick'),
          style: strongText,
          maxLines: 2,
          overflow: TextOverflow.ellipsis,
          textAlign: TextAlign.center,
        );
      }
    }
    return SizedBox(
      height: 32,
      child: Padding(
        padding: const EdgeInsets.symmetric(horizontal: 8),
        child: Center(child: text),
      ),
    );
  }
}

/// The panel of the player, the last play of the player in the open trick
/// and the buttons of the moves. A button shows when the legal moves hold
/// its move. "Play" sends any selection, so the reason of the engine
/// reaches the player.
class _ActionBar extends StatelessWidget {
  const _ActionBar({required this.controller, required this.onPlay});

  final MatchController controller;
  final VoidCallback onPlay;

  @override
  Widget build(BuildContext context) {
    final l10n = AppLocalizations.of(context);
    final view = controller.view;
    final idle = !controller.sending;
    VoidCallback? unlessSending(VoidCallback action) => idle ? action : null;

    final failure = controller.failure;
    final controls = <Widget>[
      // The error itself, for a bug report. No move is offered.
      if (failure != null)
        Text('$failure', style: smallText)
      else if (controller.canCallTichu)
        OutlinedButton(
          key: const Key('call-tichu'),
          onPressed: unlessSending(controller.callTichu),
          child: Text(l10n.callTichuButton),
        ),
    ];
    switch (failure == null ? view.phase : null) {
      case null:
        break;
      case Phase.grandTichu:
        if (controller.canDecideGrandTichu) {
          controls
            ..add(
              OutlinedButton(
                key: const Key('grand-tichu-yes'),
                onPressed: unlessSending(
                  () => controller.decideGrandTichu(true),
                ),
                child: Text(l10n.grandTichuYes),
              ),
            )
            ..add(
              FilledButton(
                key: const Key('grand-tichu-no'),
                onPressed: unlessSending(
                  () => controller.decideGrandTichu(false),
                ),
                child: Text(l10n.grandTichuNo),
              ),
            );
        }
      case Phase.exchange:
        if (controller.isExchanging) {
          controls
            ..insertAll(0, [
              for (final slot in MatchController.slotsOnScreen)
                _ExchangeSlot(controller: controller, slot: slot),
            ])
            ..add(
              FilledButton(
                key: const Key('give-cards'),
                onPressed: controller.exchangeReady && idle
                    ? controller.giveCards
                    : null,
                child: Text(l10n.giveCards),
              ),
            );
        }
      case Phase.playing:
        if (view.hand.isNotEmpty) {
          final onPass = controller.canPass && idle ? controller.pass : null;
          final onPlayCards = controller.selected.isNotEmpty && idle
              ? onPlay
              : null;
          // The filled button is the one for the usual move: "Pass" when
          // the player can only pass (E01-REQ-46), "Play" otherwise.
          final passOnly = controller.canOnlyPass;
          controls
            ..add(
              passOnly
                  ? FilledButton(
                      key: const Key('pass'),
                      onPressed: onPass,
                      child: Text(l10n.pass),
                    )
                  : OutlinedButton(
                      key: const Key('pass'),
                      onPressed: onPass,
                      child: Text(l10n.pass),
                    ),
            )
            ..add(
              passOnly
                  ? OutlinedButton(
                      key: const Key('play'),
                      onPressed: onPlayCards,
                      child: Text(l10n.play),
                    )
                  : FilledButton(
                      key: const Key('play'),
                      onPressed: onPlayCards,
                      child: Text(l10n.play),
                    ),
            );
        }
      case Phase.dragonGift:
        // The seat on the left comes first, as on the screen.
        final targets = controller.dragonTargets
          ..sort((a, b) => controller.positionOf(b) - controller.positionOf(a));
        for (final target in targets) {
          controls.add(
            FilledButton(
              key: Key('dragon-$target'),
              onPressed: unlessSending(
                () => controller.giveDragonTrick(target),
              ),
              child: Text(seatText(l10n, controller.positionOf(target))),
            ),
          );
        }
      case Phase.roundEnd || Phase.matchEnd:
        break;
    }

    return SizedBox(
      height: _height,
      child: LayoutBuilder(
        builder: (context, constraints) => Row(
          children: [
            SizedBox(
              width: _panelWidth,
              child: SeatPanel(controller: controller, position: 0, wide: true),
            ),
            // The play of the player lies above the hand, beside the panel
            // of the player (E01-REQ-42). The buttons keep their room.
            if (!seatActionOf(view, controller.seat).isNone)
              ConstrainedBox(
                constraints: BoxConstraints(
                  maxWidth: math.max(
                    60,
                    constraints.maxWidth - _panelWidth - _buttonsWidth,
                  ),
                ),
                child: Padding(
                  padding: const EdgeInsets.symmetric(horizontal: 4),
                  child: SeatPlay(
                    controller: controller,
                    seat: controller.seat,
                    maxCardWidth: 30,
                  ),
                ),
              ),
            Expanded(
              child: FittedBox(
                fit: BoxFit.scaleDown,
                alignment: Alignment.centerRight,
                child: Row(
                  children: [
                    for (final control in controls)
                      Padding(
                        padding: const EdgeInsets.symmetric(horizontal: 4),
                        child: control,
                      ),
                  ],
                ),
              ),
            ),
          ],
        ),
      ),
    );
  }

  static const double _height = 50;
  static const double _panelWidth = 170;

  /// The room that the buttons keep when the play of the player is long.
  static const double _buttonsWidth = 190;
}

/// One of the 3 places for an exchange card, with the seat that gets the
/// card.
class _ExchangeSlot extends StatelessWidget {
  const _ExchangeSlot({required this.controller, required this.slot});

  final MatchController controller;

  /// The index in [MatchController.exchangeSlots].
  final int slot;

  @override
  Widget build(BuildContext context) {
    final l10n = AppLocalizations.of(context);
    final colors = Theme.of(context).colorScheme;
    final card = controller.exchangeSlots[slot];
    final active = controller.activeSlot == slot && card == null;
    // Slot 0 is for the next seat in play order, slot 2 for the previous.
    final target = controller.seatAt(slot + 1);
    const cardWidth = 28.0;
    return GestureDetector(
      key: Key('slot-$target'),
      behavior: HitTestBehavior.opaque,
      onTap: () => controller.tapSlot(slot),
      child: Row(
        mainAxisSize: MainAxisSize.min,
        children: [
          Text(seatText(l10n, slot + 1), style: smallText),
          const SizedBox(width: 4),
          Container(
            width: cardWidth + 4,
            height: CardFace.heightFor(cardWidth) + 4,
            alignment: Alignment.center,
            decoration: BoxDecoration(
              borderRadius: BorderRadius.circular(5),
              border: Border.all(
                color: active ? colors.primary : colors.outline,
                width: active ? 2 : 1,
              ),
            ),
            child: card == null ? null : CardFace(card: card, width: cardWidth),
          ),
        ],
      ),
    );
  }
}
