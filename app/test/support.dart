import 'dart:io';

import 'package:flutter/services.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:material_ui/material_ui.dart' hide Card;
import 'package:tichu_app/app.dart';
import 'package:tichu_app/storage.dart';
import 'package:tichu_bots/tichu_bots.dart';
import 'package:tichu_engine/tichu_engine.dart';
import 'package:tichu_table/tichu_table.dart'
    show BotHolder, GameSession, HumanHolder, SeatHolder, SeatMove, SessionView;

/// A game session with hand-made views. It records each move that the
/// screen sends, answers it with [answer] and then publishes the view of
/// [next], if any.
class FakeGameSession implements GameSession {
  FakeGameSession(this._view);

  SessionView _view;
  final _listeners = <void Function()>[];

  /// Every move that the screen sent, oldest first.
  final sent = <Move>[];

  /// The answer to a move: null to accept it, or the reason.
  RejectReason? Function(Move move) answer = (_) => null;

  /// The view after an accepted move. Null for no new view.
  SessionView? Function(Move move)? next;

  /// When set, each answer waits until this completes.
  Future<void>? hold;

  bool disposed = false;

  @override
  int get seat => _view.seat;

  @override
  SessionView get view => _view;

  @override
  void addListener(void Function() listener) => _listeners.add(listener);

  @override
  void removeListener(void Function() listener) => _listeners.remove(listener);

  /// Publishes [view], as the session does after an accepted move of any
  /// seat.
  void publish(SessionView view) {
    _view = view;
    for (final listener in [..._listeners]) {
      listener();
    }
  }

  @override
  Future<RejectReason?> send(Move move) async {
    sent.add(move);
    if (hold case final hold?) await hold;
    final reason = answer(move);
    if (reason != null) return reason;
    final view = next?.call(move);
    if (view != null) publish(view);
    return null;
  }

  @override
  Object? failure;

  /// Stops the match with [error], as a session does on a bug.
  void fail(Object error) {
    failure = error;
    for (final listener in [..._listeners]) {
      listener();
    }
  }

  @override
  void dispose() => disposed = true;
}

/// The holders of a solo match: the player at seat 0 and 3 random bots.
const List<SeatHolder> soloHolders = [
  HumanHolder(''),
  BotHolder(BotSpec(botId: RandomBot.id, seed: 1)),
  BotHolder(BotSpec(botId: RandomBot.id, seed: 2)),
  BotHolder(BotSpec(botId: RandomBot.id, seed: 3)),
];

/// One play in the open trick: [cards] as `parseCards` reads them.
TrickPlay trickPlay(int seat, String cards, {int? phoenixAs}) =>
    TrickPlay(seat, classify(parseCards(cards), phoenixAs: phoenixAs)!);

/// A hand-made seat view of seat 0. [hand] is read by `parseCards`.
SeatView seatView({
  Phase phase = Phase.playing,
  String hand = '',
  List<int>? cardCounts,
  List<bool> grandTichuDecided = const [true, true, true, true],
  List<TichuCall> calls = const [
    TichuCall.none,
    TichuCall.none,
    TichuCall.none,
    TichuCall.none,
  ],
  List<bool>? exchanged,
  String? received,
  int? turn,
  List<TrickPlay> trick = const [],
  List<int> passes = const [],
  int? wish,
  List<int> finishOrder = const [],
  RoundResult? result,
  List<int> totals = const [0, 0],
  int roundIndex = 0,
  int targetPoints = 1000,
  List<bool> readyForNextRound = const [false, false, false, false],
}) {
  final cards = parseCards(hand);
  exchanged ??= phase == Phase.grandTichu || phase == Phase.exchange
      ? const [false, false, false, false]
      : const [true, true, true, true];
  final toAct = switch (phase) {
    Phase.grandTichu => [
      for (var seat = 0; seat < seatCount; seat++)
        if (!grandTichuDecided[seat]) seat,
    ],
    Phase.exchange => [
      for (var seat = 0; seat < seatCount; seat++)
        if (!exchanged[seat]) seat,
    ],
    Phase.playing || Phase.dragonGift => [turn!],
    Phase.roundEnd => [
      for (var seat = 0; seat < seatCount; seat++)
        if (!readyForNextRound[seat]) seat,
    ],
    Phase.matchEnd => const <int>[],
  };
  return SeatView(
    seat: 0,
    targetPoints: targetPoints,
    roundIndex: roundIndex,
    totals: totals,
    phase: phase,
    hand: cards,
    cardCounts: cardCounts ?? [cards.length, 14, 14, 14],
    grandTichuDecided: grandTichuDecided,
    calls: calls,
    exchanged: exchanged,
    given: null,
    received: received == null ? null : parseCards(received),
    turn: turn,
    seatsToAct: toAct,
    trick: trick,
    passes: passes,
    won: const [[], [], [], []],
    wish: wish,
    finishOrder: finishOrder,
    result: result,
    readyForNextRound: readyForNextRound,
  );
}

int _version = 0;

/// The session view of [view] with the legal moves of the engine for it.
/// [by] and [move] name the last move.
SessionView sessionView(SeatView view, {int? by, Move? move}) => SessionView(
  stateVersion: ++_version,
  view: view,
  holders: soloHolders,
  lastMove: by == null ? null : SeatMove(by, move),
);

/// The size of a phone in landscape, in logical pixels.
const Size phoneSize = Size(800, 360);

/// A small phone in landscape.
const Size smallPhoneSize = Size(640, 360);

/// Starts the app with a session that shows [view], taps "New match" and
/// returns the session.
Future<FakeGameSession> pumpMatch(
  WidgetTester tester,
  SeatView view, {
  Locale locale = const Locale('en'),
  Size size = phoneSize,
}) async {
  tester.view.physicalSize = size;
  tester.view.devicePixelRatio = 1;
  addTearDown(tester.view.reset);
  final session = FakeGameSession(sessionView(view));
  await tester.pumpWidget(
    TichuApp(
      newSession: (_) => session,
      storage: MemoryStorage(),
      locale: locale,
    ),
  );
  await tester.tap(find.byKey(const Key('new-match')));
  await tester.pumpAndSettle();
  return session;
}

/// The cards in the hand row of the player, from left to right, in the
/// text form of the engine.
List<String> handCards(WidgetTester tester) {
  final cards = <(double, String)>[];
  for (final element in find.byType(GestureDetector).evaluate()) {
    final key = element.widget.key;
    if (key is ValueKey<String> && key.value.startsWith('hand-')) {
      final box = element.renderObject! as RenderBox;
      cards.add((box.localToGlobal(Offset.zero).dx, key.value.substring(5)));
    }
  }
  cards.sort((a, b) => a.$1.compareTo(b.$1));
  return [for (final (_, card) in cards) card];
}

/// True when the card [card] of the hand is raised: the player selected it.
bool isRaised(WidgetTester tester, String card) {
  final top = tester.getTopLeft(find.byKey(Key('hand-$card'))).dy;
  final row = tester.getTopLeft(find.byKey(const Key('hand'))).dy;
  return top - row < 5;
}

/// The text of the [Text] widget with [key].
String textOf(WidgetTester tester, String key) =>
    tester.widget<Text>(find.byKey(Key(key))).data!;

/// Taps the card [card] (the text form of the engine, for example `Kj`) in
/// the hand of the player. The tap goes to the left edge of the card, which
/// no other card covers.
Future<void> tapHandCard(WidgetTester tester, String card) async {
  final finder = find.byKey(Key('hand-$card'));
  await tester.tapAt(tester.getTopLeft(finder) + const Offset(6, 30));
  await tester.pump();
}

/// Loads Roboto, the font of an Android phone, from the Flutter SDK. With
/// it a text is as wide as on a phone. Call it through `tester.runAsync`.
Future<void> loadPhoneFont() async {
  final root = Platform.environment['FLUTTER_ROOT'];
  if (root == null) throw StateError('FLUTTER_ROOT is not set');
  final loader = FontLoader('Roboto');
  for (final file in ['Roboto-Regular.ttf', 'Roboto-Medium.ttf']) {
    final bytes = File('$root/bin/cache/artifacts/material_fonts/$file')
        .readAsBytesSync();
    loader.addFont(Future.value(ByteData.sublistView(bytes)));
  }
  await loader.load();
}
