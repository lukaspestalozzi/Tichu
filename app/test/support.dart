import 'dart:async';
import 'dart:convert';
import 'dart:io';

import 'package:flutter/services.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:material_ui/material_ui.dart' hide Card;
import 'package:tichu_app/app.dart';
import 'package:tichu_app/bot_levels.dart';
import 'package:tichu_app/l10n/app_localizations.dart';
import 'package:tichu_app/look.dart';
import 'package:tichu_app/match/card_face.dart';
import 'package:tichu_app/match/match_screen.dart';
import 'package:tichu_app/match/match_table.dart';
import 'package:tichu_app/match/memory_helper.dart';
import 'package:tichu_app/match/trick_on_table.dart';
import 'package:tichu_app/match/trick_pile.dart';
import 'package:tichu_app/storage.dart';
import 'package:tichu_bots/tichu_bots.dart';
import 'package:tichu_engine/tichu_engine.dart';
import 'package:tichu_table/tichu_table.dart'
    show
        BotHolder,
        BotReport,
        BotSeatReport,
        GameSession,
        HumanHolder,
        SeatHolder,
        SessionView,
        TablePlayer;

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

  /// The bot report of the session. Null for a session with no report, as
  /// a later remote session.
  @override
  BotReport? botReport;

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

/// A table for the match screen with no radio: it records what the host
/// player does. A test changes a field and calls [changed].
class FakeMatchTable extends ChangeNotifier implements MatchTable {
  FakeMatchTable({
    this.isHost = false,
    this.linked = true,
    this.waitingPlayers = const [],
    this.drops = 0,
    this.rejoins = 0,
    this.seatedAfter,
  });

  @override
  bool isHost;
  @override
  bool linked;
  @override
  List<BotLevel> levels = appBotLevels;
  @override
  List<TablePlayer> waitingPlayers;
  @override
  int drops;
  @override
  int rejoins;
  @override
  Duration? seatedAfter;

  /// Each stand-in and each seat for a waiting player, oldest first.
  final done = <(Object, Object)>[];

  void changed() => notifyListeners();

  @override
  void seatStandIn(int seat, BotLevel level) => done.add((seat, level));

  @override
  void seatWaitingPlayer(String playerId, int seat) =>
      done.add((playerId, seat));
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

/// A finished trick with [plays]. The seat of the last play takes it,
/// unless [takenBy] names the seat that got a Dragon trick.
FinishedTrick finishedTrick(List<TrickPlay> plays, {int? takenBy}) =>
    FinishedTrick(plays: plays, takenBy: takenBy ?? plays.last.seat);

/// A hand-made seat view of seat 0. [hand] is read by `parseCards`. The
/// won cards of each seat are the cards of the [tricks] that it took.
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
  List<FinishedTrick> tricks = const [],
  int? wish,
  List<int> finishOrder = const [],
  RoundResult? result,
  List<int> totals = const [0, 0],
  List<FinishedRound> rounds = const [],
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
    rounds: rounds,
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
    won: [
      for (var seat = 0; seat < seatCount; seat++)
        [
          for (final trick in tricks)
            if (trick.takenBy == seat) ...trick.cards,
        ],
    ],
    tricks: tricks,
    wish: wish,
    finishOrder: finishOrder,
    result: result,
    readyForNextRound: readyForNextRound,
  );
}

/// The holders of a solo match with the bot of [left], [partner] and
/// [right] at these places: the seats 3, 2 and 1.
List<SeatHolder> botHolders(BotSpec left, BotSpec partner, BotSpec right) => [
  const HumanHolder(''),
  BotHolder(right),
  BotHolder(partner),
  BotHolder(left),
];

/// A bot report of a solo match with the longest thinking time, the fault
/// count and the fewest deals of the bots at the places left, partner and
/// right.
BotReport botReportOf(
  List<Duration> longest, {
  List<int> faults = const [0, 0, 0],
  List<int?> deals = const [null, null, null],
  bool resumed = false,
}) => BotReport(
  seats: {
    for (var i = 0; i < botSeatPlaces.length; i++)
      botSeatPlaces[i]: BotSeatReport(
        longestThinkingTime: longest[i],
        faults: faults[i],
        fewestDeals: deals[i],
      ),
  },
  resumed: resumed,
);

int _version = 0;

/// The session view of [view] with the legal moves of the engine for it.
SessionView sessionView(
  SeatView view, {
  List<SeatHolder> holders = soloHolders,
}) => SessionView(stateVersion: ++_version, view: view, holders: holders);

/// The size of a phone in landscape, in logical pixels.
const Size phoneSize = Size(800, 360);

/// A small phone in landscape.
const Size smallPhoneSize = Size(640, 360);

/// Starts the app with a session that shows [view], taps "New match" and
/// then "Start match" on the level screen, and returns the session. The
/// session has [holders] and [botReport].
Future<FakeGameSession> pumpMatch(
  WidgetTester tester,
  SeatView view, {
  Locale locale = const Locale('en'),
  Size size = phoneSize,
  List<SeatHolder> holders = soloHolders,
  BotReport? botReport,
}) async {
  tester.view.physicalSize = size;
  tester.view.devicePixelRatio = 1;
  addTearDown(tester.view.reset);
  final session = FakeGameSession(sessionView(view, holders: holders))
    ..botReport = botReport;
  await tester.pumpWidget(
    TichuApp(
      newSession: (_, _) => session,
      storage: MemoryStorage(),
      locale: locale,
    ),
  );
  await tester.tap(find.byKey(const Key('new-match')));
  await tester.pumpAndSettle();
  await startMatch(tester);
  return session;
}

/// The holders of a table of 2 players and 2 bots, as the phone of the
/// joiner "Anna" at seat 0 gets them from the host: the host player at seat
/// 2, a bot of the level "Rules" at seat 1 and a bot of the level "Search"
/// with limits of the host at seat 3.
const List<SeatHolder> tableHolders = [
  HumanHolder('Anna'),
  BotHolder(
    BotSpec(botId: HeuristicBot.id, level: HeuristicBot.level, seed: 1),
  ),
  HumanHolder('Berta'),
  BotHolder(
    BotSpec(
      botId: SearchBot.id,
      level: SearchBot.level,
      seed: 3,
      playouts: 80,
      budget: Duration(seconds: 2),
    ),
  ),
];

/// Shows the match screen of a Bluetooth table on top of a home route: a
/// match screen with no "Play again", as the tables screen opens it. The
/// session shows [view] with [holders], and the screen has [table]. The
/// home route has the key `home`. [memoryHelper] is the switch of the
/// settings.
Future<FakeGameSession> pumpTableMatch(
  WidgetTester tester,
  SeatView view, {
  Locale locale = const Locale('en'),
  Size size = phoneSize,
  List<SeatHolder> holders = tableHolders,
  MatchTable? table,
  BotReport? botReport,
  bool memoryHelper = true,
}) async {
  tester.view.physicalSize = size;
  tester.view.devicePixelRatio = 1;
  addTearDown(tester.view.reset);
  final session = FakeGameSession(sessionView(view, holders: holders))
    ..botReport = botReport;
  final navigator = GlobalKey<NavigatorState>();
  await tester.pumpWidget(
    MaterialApp(
      key: UniqueKey(),
      navigatorKey: navigator,
      locale: locale,
      localizationsDelegates: AppLocalizations.localizationsDelegates,
      supportedLocales: AppLocalizations.supportedLocales,
      theme: woodTheme,
      home: const Scaffold(key: Key('home')),
    ),
  );
  unawaited(
    navigator.currentState!.push(
      MaterialPageRoute<void>(
        builder: (context) => MatchScreen(
          session: session,
          onPlayAgain: null,
          table: table,
          memoryHelper: memoryHelper,
        ),
      ),
    ),
  );
  await tester.pumpAndSettle();
  return session;
}

/// Taps "Start match" on the level screen: the match starts with the
/// levels that are chosen there.
Future<void> startMatch(WidgetTester tester) async {
  await tester.tap(find.byKey(const Key('level-start')));
  await tester.pumpAndSettle();
}

/// Taps the row of the seat at [place] (3 left, 2 partner, 1 right) in the
/// card of the bot level [level] on the level screen.
Future<void> chooseLevel(WidgetTester tester, int level, int place) async {
  await tester.tap(find.byKey(Key('level-$level-seat-$place')));
  await tester.pump();
}

/// The bot level that is chosen for the seat at [place] on the level screen,
/// for the levels with the numbers [levels]. Each seat has exactly one.
int chosenLevel(
  WidgetTester tester,
  int place, {
  List<int> levels = const [0, 1, 2, 3],
}) {
  final chosen = [
    for (final level in levels)
      if (find
          .descendant(
            of: find.byKey(Key('level-$level-seat-$place')),
            matching: find.byIcon(Icons.radio_button_checked),
          )
          .evaluate()
          .isNotEmpty)
        level,
  ];
  expect(chosen, hasLength(1), reason: 'place $place');
  // Every other row shows the seat as not chosen.
  for (final level in levels) {
    expect(
      find.descendant(
        of: find.byKey(Key('level-$level-seat-$place')),
        matching: find.byIcon(Icons.radio_button_unchecked),
      ),
      level == chosen.single ? findsNothing : findsOneWidget,
    );
  }
  return chosen.single;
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

/// True when the card [card] of the hand is dim: it fits no legal play with
/// the selected cards (E01-REQ-44).
bool isDim(WidgetTester tester, String card) => tester
    .widget<CardFace>(
      find.descendant(
        of: find.byKey(Key('hand-$card')),
        matching: find.byType(CardFace),
      ),
    )
    .dimmed;

/// The hand cards that are dim, from left to right.
List<String> dimCards(WidgetTester tester) => [
  for (final card in handCards(tester))
    if (isDim(tester, card)) card,
];

/// The plays of the open trick on the table, from the first to the play to
/// beat.
List<PilePlay> pilePlays(WidgetTester tester) => tester
    .widgetList<PilePlay>(find.byType(PilePlay))
    .where((play) => '${play.key}'.contains('trick-play'))
    .toList();

/// The cards of the last play of [seat] on the table, in the text form of
/// the engine. Null when no play of the seat lies there.
List<String>? playAtSeat(WidgetTester tester, int seat) {
  final play = pilePlays(tester).where((play) => play.seat == seat).lastOrNull;
  return play == null ? null : [for (final card in play.cards) '$card'];
}

/// Opens the scores, reads the text of the target points and closes them.
Future<String> targetText(WidgetTester tester) async {
  await tester.tap(byKey('scores-button'));
  await tester.pumpAndSettle();
  final text = textOf(tester, 'score-target');
  await tester.tap(byKey('scores-close'));
  await tester.pumpAndSettle();
  return text;
}

/// Leaves the match with the menu.
Future<void> leaveMatch(WidgetTester tester) async {
  await tester.tap(byKey('menu-button'));
  await tester.pumpAndSettle();
  await tester.tap(byKey('leave'));
  await tester.pumpAndSettle();
}

/// Waits until a finished trick has gone to the seat that takes it.
Future<void> trickGoes(WidgetTester tester) async {
  await tester.pump();
  await tester.pump(TrickOnTable.rest);
  await tester.pump(TrickOnTable.leave);
}

/// True when the last play of [seat] is the play to beat.
bool isTopPlay(WidgetTester tester, int seat) =>
    pilePlays(tester).lastWhere((play) => play.seat == seat).isTop;

/// What the overview of the memory helper says about [card] (the text form
/// of the engine): played, in the hand of the player, or plain.
OverviewStatus overviewStatus(WidgetTester tester, String card) =>
    tester.widget<OverviewCard>(find.byKey(Key('overview-$card'))).status;

/// What a screen reader says for the widget with [key], for example
/// "1 card" for the small card back with a 1.
String labelOf(WidgetTester tester, String key) => tester
    .widget<Semantics>(
      find
          .descendant(
            of: byKey(key),
            matching: find.byType(Semantics),
            matchRoot: true,
          )
          .first,
    )
    .properties
    .label!;

/// True when the name of [seat] lies on ochre. The turn of the player shows
/// through "Pass" and "Play".
bool isAtTurn(WidgetTester tester, int seat) => seat == 0
    ? byKey('play').evaluate().isNotEmpty
    : labelOf(tester, 'seat-$seat-name').contains(',');

/// The label of the button of the memory helper.
String tricksButtonText(WidgetTester tester) => tester
    .widget<Text>(
      find.descendant(
        of: find.byKey(const Key('tricks-button')),
        matching: find.byType(Text),
      ),
    )
    .data!;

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

/// Taps each card of [cards] that is not selected yet. A tap can select the
/// remaining cards of a play (E01-REQ-48).
Future<void> selectHandCards(WidgetTester tester, List<String> cards) async {
  for (final card in cards) {
    if (!isRaised(tester, card)) await tapHandCard(tester, card);
  }
}

/// Loads the fonts of the app, and Roboto, the font of an Android phone,
/// from the Flutter SDK. With them a text is as wide as on a phone. Call it
/// through `tester.runAsync`.
Future<void> loadPhoneFont() async {
  for (final (family, files) in const [
    (Look.font, ['AlegreyaSans-Medium', 'AlegreyaSans-Bold']),
    (Look.brush, ['ReggaeOne-Regular']),
  ]) {
    final loader = FontLoader(family);
    for (final file in files) {
      final bytes = File('assets/fonts/$file.ttf').readAsBytesSync();
      loader.addFont(Future.value(ByteData.sublistView(bytes)));
    }
    await loader.load();
  }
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

Finder byKey(String key) => find.byKey(Key(key));

/// The stored text of a player record with the player [id] and [name].
String playerText(String id, [String? name]) =>
    jsonEncode({'schema': 1, 'id': id, 'name': name});

/// The player id and the player name in the player record of [storage], or
/// null when it has no record.
({String id, String? name})? storedPlayer(MemoryStorage storage) {
  final text = storage.values[playerRecordKey];
  if (text == null) return null;
  final record = jsonDecode(text) as Map<String, dynamic>;
  expect(record['schema'], 1);
  return (id: record['id'] as String, name: record['name'] as String?);
}

/// A storage in memory whose calls a test can stop or make fail.
class TestStorage implements AppStorage {
  TestStorage([Map<String, String> values = const {}])
    : inner = MemoryStorage(values);

  final MemoryStorage inner;

  /// The calls that fail: "read", "write", "delete", or a key of the
  /// storage for every call with that key.
  final failing = <String>{};

  /// The answer to a call waits until its gate completes. The names are
  /// those of [failing].
  final gates = <String, Completer<void>>{};

  /// The calls that the storage has got, oldest first.
  final calls = <String>[];

  Future<void> _call(String name, String key) async {
    calls.add(name);
    if (gates[name] ?? gates[key] case final gate?) await gate.future;
    if (failing.contains(name) || failing.contains(key)) {
      throw StateError('the storage failed');
    }
  }

  @override
  Future<String?> read(String key) async {
    await _call('read', key);
    return inner.read(key);
  }

  @override
  Future<void> write(String key, String value) async {
    await _call('write', key);
    return inner.write(key, value);
  }

  @override
  Future<void> delete(String key) async {
    await _call('delete', key);
    return inner.delete(key);
  }
}
