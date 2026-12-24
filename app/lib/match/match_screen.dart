import 'dart:async';

import 'package:flutter/services.dart';
import 'package:material_ui/material_ui.dart' hide Card;
import 'package:tichu_engine/tichu_engine.dart';
import 'package:tichu_table/tichu_table.dart'
    show GameSession, SessionView, TableClosed, TableClosedReason;

import '../l10n/app_localizations.dart';
import '../look.dart';
import 'card_face.dart';
import 'hand_row.dart';
import 'match_controller.dart';
import 'match_table.dart';
import 'memory_helper.dart';
import 'moments.dart';
import 'result_view.dart';
import 'scores_sheet.dart';
import 'seat_panel.dart';
import 'styles.dart';
import 'table_layout.dart';
import 'table_notices.dart';
import 'texts.dart';
import 'trick_on_table.dart';
import 'trick_pile.dart';

/// The table of one match, in landscape: the seats of the others at the
/// left, at the top and at the right, the open trick as a pile in the
/// middle and the hand of the player in one row at the bottom. Each button
/// has one fixed place (E05-REQ-27, [TableLayout]).
///
/// The screen reads the view of [session] and sends each move of the player
/// to it (AD-6). It never calls `apply` of the rules engine. The screen
/// owns the session and disposes it.
class MatchScreen extends StatefulWidget {
  const MatchScreen({
    super.key,
    required this.session,
    required this.onPlayAgain,
    this.table,
    this.memoryHelper = true,
  });

  final GameSession session;

  /// What only a Bluetooth table has, or null for a solo match: the screen
  /// then asks nothing at a leave and shows no line of a table.
  final MatchTable? table;

  /// The switch of the memory helper in the settings, as it was when the
  /// screen opened. Off, "Tricks" shows the last finished trick only
  /// (E04-REQ-15).
  final bool memoryHelper;

  /// Called at "Play again" with the last view of the ended match
  /// (E05-REQ-43). Null for a match with no "Play again": the match of a
  /// Bluetooth table.
  final void Function(SessionView ended)? onPlayAgain;

  @override
  State<MatchScreen> createState() => _MatchScreenState();
}

class _MatchScreenState extends State<MatchScreen> {
  late final MatchController _controller = MatchController(widget.session);
  late final TrickOnTable _trick = TrickOnTable(_controller);
  late final Moments _moments = Moments(_controller, _trick);
  late int? _turn;

  /// Everything that changes the screen.
  late final Listenable _changes = Listenable.merge([
    _controller,
    _trick,
    _moments,
    widget.table,
  ]);

  @override
  void initState() {
    super.initState();
    _turn = _controller.view.turn;
    _controller.addListener(_vibrateAtTurn);
  }

  @override
  void didChangeDependencies() {
    super.didChangeDependencies();
    _trick.lessMotion = MediaQuery.disableAnimationsOf(context);
  }

  /// The phone vibrates one time when the turn comes to the player
  /// (E05-REQ-38).
  void _vibrateAtTurn() {
    final turn = _controller.view.turn;
    if (turn == _turn) return;
    _turn = turn;
    if (turn == _controller.seat) unawaited(HapticFeedback.vibrate());
  }

  @override
  void dispose() {
    _moments.dispose();
    _trick.dispose();
    _controller.dispose();
    widget.session.dispose();
    super.dispose();
  }

  /// Back to the home screen, with no question: the app has saved the
  /// match, and the home screen offers to continue it (E01-REQ-38). The
  /// back button of the phone does the same. The screen leaves the tree
  /// and disposes the session.
  void _leave() => Navigator.of(context).pop();

  /// True while a leave takes something from the others: the match of a
  /// Bluetooth table runs (E03-REQ-53).
  bool get _asksToLeave =>
      widget.table != null &&
      _controller.view.phase != Phase.matchEnd &&
      _controller.failure == null;

  /// Leaves the match, after the question of a Bluetooth table.
  Future<void> _wantToLeave() async {
    final table = widget.table;
    if (table != null && _asksToLeave) {
      final leave = await askLeaveTable(context, host: table.isHost);
      if (!leave || !mounted) return;
    }
    _leave();
  }

  /// The menu: a sheet with "Continue" and "Leave the match".
  Future<void> _menu() async {
    final leave = await showPaper<bool>(context, (context) {
      final l10n = AppLocalizations.of(context);
      return AlertDialog(
        title: Text(l10n.menuButton),
        actions: [
          OutlinedButton(
            key: const Key('leave'),
            onPressed: () => Navigator.of(context).pop(true),
            child: Text(l10n.leaveMatch),
          ),
          FilledButton(
            key: const Key('menu-continue'),
            onPressed: () => Navigator.of(context).pop(false),
            child: Text(l10n.menuContinue),
          ),
        ],
      );
    });
    if ((leave ?? false) && mounted) await _wantToLeave();
  }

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

  /// Asks before a call goes to the game session (E05-REQ-31): it cannot be
  /// taken back.
  Future<void> _call(TichuCall call) async {
    final grand = call == TichuCall.grandTichu;
    final yes = await showPaper<bool>(context, (context) {
      final l10n = AppLocalizations.of(context);
      return AlertDialog(
        key: const Key('confirm-call'),
        title: Text(grand ? l10n.confirmGrandTichu : l10n.confirmTichu),
        content: Text(l10n.confirmPoints(call.points)),
        actionsAlignment: MainAxisAlignment.spaceBetween,
        actions: [
          OutlinedButton(
            key: const Key('confirm-no'),
            onPressed: () => Navigator.of(context).pop(false),
            child: Text(l10n.no),
          ),
          FilledButton(
            key: const Key('confirm-yes'),
            onPressed: () => Navigator.of(context).pop(true),
            child: Text(
              grand ? l10n.confirmYesGrandTichu : l10n.confirmYesTichu,
            ),
          ),
        ],
      );
    });
    if (yes != true || !mounted) return;
    await (grand
        ? _controller.decideGrandTichu(true)
        : _controller.callTichu());
  }

  /// True for the lower reading, false for the higher one, null when the
  /// player closed the question.
  Future<bool?> _askPhoenix(PlayChoice choice) => showPaper<bool>(context, (
    context,
  ) {
    final l10n = AppLocalizations.of(context);
    return AlertDialog(
      title: Text(l10n.phoenixTitle),
      actions: [
        OutlinedButton(
          key: const Key('phoenix-lower'),
          onPressed: () => Navigator.of(context).pop(true),
          child: Text(l10n.phoenixAs(rankText(l10n, choice.lowerPhoenixRank!))),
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
  });

  static const int _noWish = 0;

  /// The wished rank, [_noWish], or null when the player closed the
  /// question.
  Future<int?> _askWish() => showPaper<int>(context, (context) {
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
                    child: Text(rankText(l10n, rank), style: brushLabel),
                  ),
                ),
            ],
          ),
        ),
      ),
      actions: [
        OutlinedButton(
          key: const Key('wish-none'),
          onPressed: () => Navigator.of(context).pop(_noWish),
          child: Text(l10n.noWish),
        ),
      ],
    );
  });

  @override
  Widget build(BuildContext context) {
    return MediaQuery.withClampedTextScaling(
      maxScaleFactor: 1.15,
      child: Scaffold(
        body: Wood(
          child: SafeArea(
            child: LayoutBuilder(
              builder: (context, constraints) => ListenableBuilder(
                listenable: _changes,
                builder: (context, _) {
                  final phase = _controller.view.phase;
                  // A table that is closed has no next round: its text
                  // shows in place of a round result. Nothing covers a
                  // match result (E03-REQ-45).
                  final closed = _controller.failure is TableClosed;
                  // The last trick of the round stays for its moment.
                  final ended =
                      (phase == Phase.matchEnd ||
                          (phase == Phase.roundEnd && !closed)) &&
                      !_trick.isBusy;
                  final layout = TableLayout(
                    constraints.biggest,
                    question: _controller.dragonTargets.isNotEmpty,
                    notice: hasTableNotice(_controller, widget.table),
                  );
                  final table = Stack(
                    children: [
                      if (ended)
                        Positioned.fill(
                          top: 8,
                          bottom: 8,
                          left: TableLayout.margin,
                          right: TableLayout.margin,
                          child: ResultView(
                            controller: _controller,
                            table: widget.table,
                            memoryHelper: widget.memoryHelper,
                            onHome: _wantToLeave,
                            onPlayAgain: switch (widget.onPlayAgain) {
                              null => null,
                              final onPlayAgain => () => onPlayAgain(
                                _controller.sessionView,
                              ),
                            },
                          ),
                        )
                      else ...[
                        ..._table(layout),
                        _TopLine(
                          controller: _controller,
                          layout: layout,
                          memoryHelper: widget.memoryHelper,
                          onMenu: _menu,
                        ),
                      ],
                    ],
                  );
                  if (widget.table == null) return table;
                  return PopScope(
                    canPop: !_asksToLeave,
                    onPopInvokedWithResult: (left, _) {
                      if (!left) unawaited(_wantToLeave());
                    },
                    child: table,
                  );
                },
              ),
            ),
          ),
        ),
      ),
    );
  }

  List<Widget> _table(TableLayout layout) => [
    // The word for a bomb of the seat on the left needs this place.
    if (_moments.bombPosition != 3)
      if (_controller.view.wish case final wish?)
        Positioned(
          left: TableLayout.margin,
          top: 36,
          child: Text(
            AppLocalizations.of(context)
                .openWish(rankText(AppLocalizations.of(context), wish)),
            key: const Key('score-wish'),
            style: tableText.copyWith(
              color: Look.wish,
              fontWeight: FontWeight.w700,
            ),
          ),
        ),
    for (final position in const [3, 2, 1])
      Positioned(
        left: switch (position) {
          3 => TableLayout.margin,
          2 => layout.size.width / 2 - layout.partnerHalf,
          _ => null,
        },
        right: switch (position) {
          1 => TableLayout.margin,
          2 => layout.size.width / 2 - layout.partnerHalf,
          _ => null,
        },
        top: position == 2 ? 5 : layout.seatTop,
        width: position == 2 ? null : TableLayout.seatWidth,
        height: position == 2 ? 28 : null,
        child: SeatPlate(
          controller: _controller,
          trick: _trick,
          position: position,
          layout: layout,
          table: widget.table,
        ),
      ),
    Positioned.fill(
      child: TrickPile(controller: _controller, trick: _trick, layout: layout),
    ),
    ..._own(layout),
    if (_controller.isExchanging)
      for (final slot in MatchController.slotsOnScreen)
        _exchangeSlot(layout, slot),
    ..._buttons(layout),
    Positioned(
      // The buttons before it come and go: the row keeps the card that is
      // under the finger.
      key: const ValueKey('hand-row'),
      left: 0,
      right: 0,
      bottom: 7,
      child: HandRow(controller: _controller, cardWidth: layout.handCard),
    ),
    if (_moments.call case final moment?)
      CallMoment(controller: _controller, layout: layout, moment: moment),
    if (_moments.bomb case final index?)
      BombMoment(
        controller: _controller,
        trick: _trick,
        layout: layout,
        index: index,
      ),
    ..._messages(layout),
  ];

  /// What the player sees of the own seat: the call, "passes" or the finish
  /// place, and the won tricks, at the bottom left. "Tichu" has the same
  /// place while the player may still call it.
  List<Widget> _own(TableLayout layout) {
    final l10n = AppLocalizations.of(context);
    final seat = _controller.seat;
    final offer = _controller.canCallTichu && _controller.failure == null;
    return [
      Positioned(
        key: Key('seat-$seat'),
        left: TableLayout.margin,
        top: layout.buttonTop,
        height: TableLayout.buttonHeight,
        width: TableLayout.seatWidth,
        child: offer
            ? OutlinedButton(
                key: const Key('call-tichu'),
                onPressed: _unlessSending(() => _call(TichuCall.tichu)),
                child: Text(l10n.callTichuButton, style: brushLabel),
              )
            : FittedBox(
                fit: BoxFit.scaleDown,
                alignment: Alignment.centerLeft,
                child: Row(
                  spacing: 8,
                  children: [
                    WonTricks(
                      controller: _controller,
                      trick: _trick,
                      seat: seat,
                    ),
                    Column(
                      crossAxisAlignment: CrossAxisAlignment.start,
                      children: [
                        ?seatCall(l10n, _controller.view, seat),
                        ?seatState(l10n, _controller.view, seat),
                      ],
                    ),
                  ],
                ),
              ),
      ),
    ];
  }

  VoidCallback? _unlessSending(VoidCallback action) =>
      _controller.sending ? null : action;

  /// The buttons of the moves. A button shows when the legal moves hold its
  /// move; "Pass" and "Play" also show, faint, for the whole turn of the
  /// player. "Play" sends any selection, so the reason of the engine reaches
  /// the player.
  List<Widget> _buttons(TableLayout layout) {
    if (_controller.failure != null) return const [];
    final l10n = AppLocalizations.of(context);
    final view = _controller.view;
    switch (view.phase) {
      case Phase.grandTichu:
        if (!_controller.canDecideGrandTichu) return const [];
        return [
          Positioned(
            left: 0,
            right: 0,
            top: layout.size.height * 0.33 + 34,
            height: TableLayout.buttonHeight,
            child: Row(
              mainAxisAlignment: MainAxisAlignment.center,
              spacing: 24,
              children: [
                OutlinedButton(
                  key: const Key('grand-tichu-yes'),
                  onPressed: _unlessSending(() => _call(TichuCall.grandTichu)),
                  child: Text(l10n.grandTichuYes, style: brushLabel),
                ),
                FilledButton(
                  key: const Key('grand-tichu-no'),
                  onPressed: _unlessSending(
                    () => _controller.decideGrandTichu(false),
                  ),
                  child: Text(l10n.grandTichuNo),
                ),
              ],
            ),
          ),
        ];
      case Phase.exchange:
        if (!_controller.isExchanging) return const [];
        return [
          Positioned(
            right: TableLayout.margin,
            top: layout.buttonTop,
            height: TableLayout.buttonHeight,
            child: FilledButton(
              key: const Key('give-cards'),
              onPressed: _controller.exchangeReady && !_controller.sending
                  ? _controller.giveCards
                  : null,
              child: Text(l10n.giveCards),
            ),
          ),
        ];
      case Phase.playing:
        final own = view.turn == _controller.seat;
        if (view.hand.isEmpty || !(own || _controller.canPlayCards)) {
          return const [];
        }
        // The main button is the one for the usual move: "Pass" when the
        // player can only pass (E01-REQ-46), "Play" otherwise.
        final passOnly = _controller.canOnlyPass;
        final onPlay = _controller.selected.isEmpty || _controller.sending
            ? null
            : _play;
        final onPass = _controller.canPass && !_controller.sending
            ? _controller.pass
            : null;
        const pass = Key('pass');
        const play = Key('play');
        return [
          // Nothing to pass: a lead, or a bomb out of turn.
          if (own && view.trick.isNotEmpty)
            Positioned(
              right: layout.passRight,
              top: layout.buttonTop,
              width: layout.passWidth,
              height: TableLayout.buttonHeight,
              child: passOnly
                  ? FilledButton(
                      key: pass,
                      onPressed: onPass,
                      child: Text(l10n.pass),
                    )
                  : OutlinedButton(
                      key: pass,
                      onPressed: onPass,
                      child: Text(l10n.pass),
                    ),
            ),
          Positioned(
            right: TableLayout.margin,
            top: layout.buttonTop,
            width: layout.playWidth,
            height: TableLayout.buttonHeight,
            child: passOnly
                ? OutlinedButton(
                    key: play,
                    onPressed: onPlay,
                    child: Text(l10n.play),
                  )
                : FilledButton(
                    key: play,
                    onPressed: onPlay,
                    child: Text(l10n.play),
                  ),
          ),
        ];
      case Phase.dragonGift:
        return [
          for (final target in _controller.dragonTargets)
            _dragonButton(layout, target),
        ];
      case Phase.roundEnd || Phase.matchEnd:
        return const [];
    }
  }

  /// Each answer to the Dragon question lies on the side of its seat.
  Widget _dragonButton(TableLayout layout, int target) {
    final l10n = AppLocalizations.of(context);
    final position = _controller.positionOf(target);
    final inset = layout.dragonInset;
    return Positioned(
      left: position == 3 ? inset : null,
      right: position == 1 ? inset : null,
      top: layout.dragonTop,
      width: TableLayout.dragonWidth,
      height: TableLayout.buttonHeight,
      child: FilledButton(
        key: Key('dragon-$target'),
        onPressed: _unlessSending(() => _controller.giveDragonTrick(target)),
        child: Text(l10n.dragonTo(seatText(l10n, position))),
      ),
    );
  }

  /// The place for the exchange card of one seat, in front of that seat
  /// (E05-REQ-30). [slot] is the index in [MatchController.exchangeSlots].
  Widget _exchangeSlot(TableLayout layout, int slot) {
    final position = slot + 1;
    final width = layout.narrow ? 44.0 : 50.0;
    final height = CardFace.heightFor(width);
    final aside = layout.narrow ? 130.0 : 190.0;
    final centre = Offset(
      layout.size.width / 2 +
          switch (position) {
            3 => -aside,
            1 => aside,
            _ => 0,
          },
      layout.size.height * 0.36 + (position == 2 ? -14 : 8),
    );
    final card = _controller.exchangeSlots[slot];
    final active = _controller.activeSlot == slot && card == null;
    return Positioned(
      left: centre.dx - width / 2,
      top: centre.dy - height / 2,
      width: width,
      height: height,
      child: Semantics(
        button: true,
        label: seatText(AppLocalizations.of(context), position),
        child: GestureDetector(
          key: Key('slot-${_controller.seatAt(position)}'),
          behavior: HitTestBehavior.opaque,
          onTap: () => _controller.tapSlot(slot),
          child: card == null
              ? CustomPaint(painter: _EmptySlotPainter(active: active))
              : CardFace(card: card, width: width),
        ),
      ),
    );
  }

  /// The texts on the table: what the screen asks of the player, what
  /// happened to the trick that has just ended and the points in the open
  /// trick; and on paper, over the table, why a move was rejected.
  List<Widget> _messages(TableLayout layout) {
    final l10n = AppLocalizations.of(context);
    final view = _controller.view;
    final seat = _controller.seat;
    Widget line(String key, String text, double centre) => Positioned(
      left: layout.pile.left,
      right: layout.pile.left,
      top: centre - 26,
      height: 52,
      child: Center(
        child: Text(
          text,
          key: Key(key),
          style: messageStyle,
          textAlign: TextAlign.center,
          maxLines: 2,
        ),
      ),
    );

    final failure = _controller.failure;
    final rejection = _controller.rejection;
    // E03-REQ-45: the table of a joiner is closed. The text names the
    // reason, and the one step that is left is the way home.
    final closed = switch (failure) {
      TableClosed(reason: TableClosedReason.endedByHost) =>
        l10n.tableProblemClosed,
      TableClosed(reason: TableClosedReason.lost) => l10n.tableLostInMatch,
      _ => null,
    };
    if (failure != null || rejection != null) {
      return [
        Positioned(
          left: 60,
          right: 60,
          bottom: layout.size.height - layout.buttonTop + 6,
          child: Center(
            child: OnPaper(
              child: Container(
                constraints: const BoxConstraints(maxWidth: 440),
                padding: const EdgeInsets.symmetric(
                  horizontal: 16,
                  vertical: 8,
                ),
                decoration: sheetDecoration,
                child: Column(
                  mainAxisSize: MainAxisSize.min,
                  children: [
                    Text(
                      closed ??
                          (failure != null
                              ? l10n.matchFailed
                              : rejectReasonText(l10n, rejection!)),
                      key: Key(failure != null ? 'failure' : 'rejection'),
                      style: strongText,
                      textAlign: TextAlign.center,
                    ),
                    if (closed != null)
                      Padding(
                        padding: const EdgeInsets.only(top: 8, bottom: 4),
                        child: SizedBox(
                          height: TableLayout.buttonHeight,
                          child: FilledButton(
                            key: const Key('failure-home'),
                            onPressed: _leave,
                            child: Text(l10n.backToHome),
                          ),
                        ),
                      )
                    // The error itself, for a bug report. No move is
                    // offered.
                    else if (failure != null)
                      Text(
                        '$failure',
                        style: tableText,
                        maxLines: 3,
                        overflow: TextOverflow.ellipsis,
                      ),
                  ],
                ),
              ),
            ),
          ),
        ),
      ];
    }
    final points = [
      for (final play in _trick.plays)
        for (final card in play.combination.cards) card.points,
    ].fold(0, (sum, each) => sum + each);
    final middle = layout.size.height * 0.36;
    // A call has the middle of the table for its moment.
    final free = _moments.call == null;
    final notice = _notice(layout);
    if (notice != null) {
      // In the middle the line takes the place of the text of the phase.
      final middle = TableNotice.inMiddle(_controller, _trick);
      return [
        notice,
        if (!middle && view.phase == Phase.grandTichu)
          line('prompt', l10n.grandTichuQuestion, layout.size.height * 0.33),
        if (!middle && view.phase == Phase.exchange)
          line('prompt', l10n.exchangePrompt, layout.noticeTop - 14),
        if (_trick.plays.isNotEmpty) ?_points(layout, points),
      ];
    }
    switch (view.phase) {
      case Phase.grandTichu:
        return [
          if (free)
            line(
              'prompt',
              _controller.canDecideGrandTichu
                  ? l10n.grandTichuQuestion
                  : l10n.waitingForOthers,
              layout.size.height * 0.33,
            ),
        ];
      case Phase.exchange:
        return view.exchanged[seat]
            ? [if (free) line('prompt', l10n.waitingForOthers, middle)]
            : [line('prompt', l10n.exchangePrompt, layout.buttonTop - 2)];
      case Phase.dragonGift:
        return [
          if (_controller.dragonTargets.isNotEmpty)
            Positioned(
              left: layout.pile.left,
              right: layout.pile.left,
              top: layout.handTop - TableLayout.raise - 23,
              height: 22,
              child: FittedBox(
                fit: BoxFit.scaleDown,
                child: Text(
                  l10n.dragonPrompt(points),
                  key: const Key('prompt'),
                  style: messageStyle,
                ),
              ),
            ),
        ];
      case Phase.playing:
        final afterTrick = afterTrickText(l10n, view, _controller.positionOf);
        final firstLead = firstLeadText(l10n, view, _controller.positionOf);
        return [
          if (free && afterTrick != null && !_trick.isBusy)
            line('after-trick', afterTrick, middle),
          if (free && firstLead != null) line('first-lead', firstLead, middle),
          if (_trick.plays.isNotEmpty) ?_points(layout, points),
        ];
      case Phase.roundEnd || Phase.matchEnd:
        return const [];
    }
  }

  /// The line of a Bluetooth table on the wood, or null. The word of a call
  /// has the middle of the table, and the word for a bomb of the player the
  /// room above the hand.
  Widget? _notice(TableLayout layout) {
    final table = widget.table;
    if (table == null || !layout.notice) return null;
    if (_moments.call != null || _moments.bombPosition == 0) return null;
    return TableNotice(
      controller: _controller,
      trick: _trick,
      layout: layout,
      table: table,
    );
  }

  /// The points in the open trick, beside the pile (E05-REQ-28). With the
  /// line of a Bluetooth table above the hand, and on a small phone at
  /// such a table, where the seat on the left can be higher, they lie at
  /// the top left, under the wish. Null while the word for a bomb has their
  /// place.
  Widget? _points(TableLayout layout, int points) {
    final top = widget.table != null && (layout.narrow || layout.notice);
    if (_moments.bombPosition == (top ? 3 : 0)) return null;
    return Positioned(
      left: top ? TableLayout.margin : layout.pointsLeft,
      top: top ? (_controller.view.wish == null ? 36 : 59) : layout.pointsTop,
      child: Text(
        AppLocalizations.of(context).trickPoints(points),
        key: const Key('trick-points'),
        style: top ? tableText.copyWith(height: 1.1) : tableText,
      ),
    );
  }
}

/// The dashed outline of an empty place for an exchange card. The place
/// that gets the next tapped card is stronger.
class _EmptySlotPainter extends CustomPainter {
  const _EmptySlotPainter({required this.active});

  final bool active;

  @override
  void paint(Canvas canvas, Size size) {
    final paint = Paint()
      ..color = Look.onWood.withValues(alpha: active ? 1 : 0.55)
      ..style = PaintingStyle.stroke
      ..strokeWidth = active ? 2.4 : 1.6;
    final outline = Path()
      ..addRRect(
        RRect.fromRectAndRadius(Offset.zero & size, const Radius.circular(5)),
      );
    for (final metric in outline.computeMetrics()) {
      for (var at = 0.0; at < metric.length; at += 9) {
        canvas.drawPath(metric.extractPath(at, at + 5), paint);
      }
    }
  }

  @override
  bool shouldRepaint(_EmptySlotPainter oldDelegate) =>
      oldDelegate.active != active;
}

/// The line at the top: the score with the own team first and the round on
/// the left; the tricks, the scores and the menu on the right.
class _TopLine extends StatelessWidget {
  const _TopLine({
    required this.controller,
    required this.layout,
    required this.memoryHelper,
    required this.onMenu,
  });

  final MatchController controller;
  final TableLayout layout;
  final bool memoryHelper;
  final VoidCallback onMenu;

  @override
  Widget build(BuildContext context) {
    final l10n = AppLocalizations.of(context);
    final view = controller.view;
    final own = controller.ownTeam;
    var totals = (view.totals[own], view.totals[1 - own]);
    if (view.phase == Phase.roundEnd || view.phase == Phase.matchEnd) {
      // The last trick still lies on the table: the points of the round
      // show with the result.
      final score = view.result!.score;
      totals = (totals.$1 - score[own], totals.$2 - score[1 - own]);
    }
    final narrow = layout.narrow;
    // The partner has the middle of the line.
    final side = layout.size.width / 2 - layout.partnerHalf - 14;
    Widget button(String key, String text, VoidCallback onPressed) =>
        TextButton(
          key: Key(key),
          style: TextButton.styleFrom(
            padding: EdgeInsets.symmetric(horizontal: narrow ? 4 : 9),
            minimumSize: const Size(44, 36),
            textStyle: TextStyle(
              fontFamily: Look.font,
              fontSize: narrow ? 15 : 17,
              fontWeight: FontWeight.w500,
            ),
          ),
          onPressed: onPressed,
          child: Text(text),
        );
    return Positioned(
      left: TableLayout.margin,
      right: TableLayout.margin - (narrow ? 4 : 9),
      top: 2,
      height: 36,
      child: Row(
        mainAxisAlignment: MainAxisAlignment.spaceBetween,
        children: [
          SizedBox(
            width: side,
            child: FittedBox(
              fit: BoxFit.scaleDown,
              alignment: Alignment.centerLeft,
              child: Row(
                spacing: 10,
                children: [
                  Text(
                    l10n.scoreTotals(
                      pointsText(totals.$1),
                      pointsText(totals.$2),
                    ),
                    key: const Key('score-totals'),
                    semanticsLabel: l10n.scoreTotalsLabel(totals.$1, totals.$2),
                    style: scoreStyle,
                  ),
                  Text(l10n.roundNumber(view.roundIndex + 1), style: tableText),
                ],
              ),
            ),
          ),
          Row(
            mainAxisSize: MainAxisSize.min,
            children: [
              button(
                'tricks-button',
                l10n.tricksButton,
                () => showMemoryHelper(context, controller, on: memoryHelper),
              ),
              button(
                'scores-button',
                l10n.scoresButton,
                () => showScores(context, controller),
              ),
              button('menu-button', l10n.menuButton, onMenu),
            ],
          ),
        ],
      ),
    );
  }
}
