import 'dart:convert';

import 'package:flutter_test/flutter_test.dart';
import 'package:material_ui/material_ui.dart';
import 'package:tichu_app/app.dart';
import 'package:tichu_app/ble/ble_joiner_link.dart';
import 'package:tichu_app/ble/bluetooth_parts.dart';
import 'package:tichu_app/bot_levels.dart';
import 'package:tichu_app/match/match_screen.dart';
import 'package:tichu_app/solo.dart';
import 'package:tichu_app/storage.dart';
import 'package:tichu_app/table/table_controller.dart';
import 'package:tichu_app/table/tables_screen.dart';
import 'package:tichu_engine/tichu_engine.dart';
import 'package:tichu_table/tichu_table.dart';

import '../ble/fake_ble.dart';
import '../ble/fake_time.dart';
import '../support.dart';
import 'table_support.dart';

/// One phone of the test: the whole app in its own part of the screen,
/// with its ports on the fake radio and a saved solo match.
class AppPhone {
  AppPhone(
    FakeRadio radio,
    this.id,
    String name, {
    required String playerId,
    required String savedMatch,
    this.locale = const Locale('en'),
  }) : peripheral = radio.peripheral(id),
       central = radio.central(id),
       storage = playerStorage(playerId, name) {
    storage.values[savedSoloMatchKey] = savedMatch;
  }

  /// The device id on the radio, and the key of the app on the screen.
  final String id;
  final Locale locale;
  final FakePeripheralPort peripheral;
  final FakeCentralPort central;
  final MemoryStorage storage;

  /// Each call of the wake lock.
  final screenOn = <bool>[];

  Widget build() => SizedBox(
    key: Key(id),
    height: phoneSize.height,
    child: TichuApp(
      key: UniqueKey(),
      storage: storage,
      locale: locale,
      bluetooth: BluetoothParts(
        peripheral: peripheral,
        central: central,
        keepScreenOn: (on) async => screenOn.add(on),
      ),
    ),
  );

  /// The widget with [key] on this phone.
  Finder at(String key) => find.descendant(of: byKey(id), matching: byKey(key));

  Finder get match =>
      find.descendant(of: byKey(id), matching: find.byType(MatchScreen));

  Finder get tables =>
      find.descendant(of: byKey(id), matching: find.byType(TablesScreen));

  String text(WidgetTester tester, String key) =>
      tester.widget<Text>(at(key)).data!;

  GameSession session(WidgetTester tester) =>
      tester.widget<MatchScreen>(match).session;

  Future<void> tap(WidgetTester tester, String key) async {
    await tester.tap(at(key));
    await tester.pumpAndSettle();
    await settle(tester);
  }
}

void main() {
  late FakeRadio radio;
  late String saved;
  late AppPhone host;
  late AppPhone joiner;

  setUp(() {
    radio = FakeRadio();
    // A solo match that each phone has saved before.
    TableSnapshot? match;
    newSoloSession((
      bots: {for (final place in botSeatPlaces) place: rulesBotLevel},
      targetPoints: soloTargetPoints,
    ), (snapshot) => match = snapshot).dispose();
    saved = jsonEncode(match!.toJson());
  });

  /// Shows the apps of the 2 phones, one above the other, and brings both
  /// to the open table of the host: Berta hosts, Anna has joined. The host
  /// phone has the stored settings [hostSettings], or none.
  Future<void> pumpTable(
    WidgetTester tester, {
    Locale joinerLocale = const Locale('en'),
    String? hostSettings,
  }) async {
    host = AppPhone(
      radio,
      'host-phone',
      'Berta',
      playerId: 'bbbb000000000000',
      savedMatch: saved,
    );
    if (hostSettings != null) host.storage.values[settingsKey] = hostSettings;
    joiner = AppPhone(
      radio,
      'joiner-phone',
      'Anna',
      playerId: 'aaaa000000000000',
      savedMatch: saved,
      locale: joinerLocale,
    );
    tester.view.physicalSize = Size(phoneSize.width, 2 * phoneSize.height);
    tester.view.devicePixelRatio = 1;
    addTearDown(tester.view.reset);
    await tester.pumpWidget(
      Column(
        textDirection: TextDirection.ltr,
        children: [host.build(), joiner.build()],
      ),
    );
    await tester.pumpAndSettle();
    await settle(tester);
    expect(host.at('continue-match'), findsOneWidget);
    expect(joiner.at('continue-match'), findsOneWidget);

    await host.tap(tester, 'play-with-friends');
    await host.tap(tester, 'table-create');
    await joiner.tap(tester, 'play-with-friends');
    await joiner.tap(tester, 'table-host-phone');
    expect(host.text(tester, 'table-seat-1-name'), 'Anna');
    expect(joiner.text(tester, 'table-seat-0-name'), 'Berta');
  }

  /// Ends both apps: no timer of a table is left.
  Future<void> end(WidgetTester tester) async {
    await tester.pumpWidget(const SizedBox());
    await settle(tester);
    await settle(tester);
  }

  /// The saved solo match of [phone] is as it was, and the table has
  /// stored nothing but the player.
  void expectSavedMatchUntouched(WidgetTester tester, AppPhone phone) {
    expect(phone.storage.values[savedSoloMatchKey], saved);
    expect(phone.storage.values.keys.toSet(), {
      playerRecordKey,
      savedSoloMatchKey,
    });
    expect(phone.at('continue-match'), findsOneWidget);
    expect(phone.at('saved-standing'), findsOneWidget);
  }

  testWidgets('E03-REQ-44, E03-REQ-45: a host and a joiner play a match to '
      '250 points on their 2 screens: both show the match result with the '
      'same score and no "Play again", "Home" leads home and closes the '
      'table, and the saved solo match of each phone is untouched', (
    tester,
  ) async {
    await pumpTable(tester);
    await host.tap(tester, 'table-target');
    await host.tap(tester, 'table-target-250');
    expect(joiner.text(tester, 'table-target-text'), 'Target points: 250');

    await host.tap(tester, 'table-start');

    // E03-REQ-44: each phone shows the match of its seat with its hand.
    expect(host.match, findsOneWidget);
    expect(joiner.match, findsOneWidget);
    final ours = host.session(tester);
    final theirs = joiner.session(tester);
    expect(ours, isA<LocalGameSession>());
    expect(theirs, isA<RemoteGameSession>());
    expect((ours.seat, theirs.seat), (0, 1));
    expect(ours.view.view.targetPoints, 250);
    expect(theirs.view.view.targetPoints, 250);
    expect(theirs.view.view.hand, isNot(ours.view.view.hand));
    for (final phone in [host, joiner]) {
      expect(
        find.descendant(of: phone.match, matching: byKey('hand')),
        findsOneWidget,
      );
      expect(phone.at('grand-tichu-no'), findsOneWidget);
    }

    // The 2 players play their seats, the bots of the host the other 2.
    final players = [SeatPlayer(ours), SeatPlayer(theirs)];
    bool over(GameSession session) => session.view.view.phase == Phase.matchEnd;
    for (var i = 0; i < 3000 && !(over(ours) && over(theirs)); i++) {
      await settle(tester, LocalGameSession.defaultBotPace);
      expect(tester.takeException(), isNull);
      expect(ours.failure, isNull);
      expect(theirs.failure, isNull);
    }
    for (final player in players) {
      player.stop();
    }
    expect(over(ours), isTrue);
    expect(over(theirs), isTrue);
    // The last trick stays for its moment, then the result shows.
    for (var i = 0; i < 5; i++) {
      await settle(tester, second);
    }
    await tester.pumpAndSettle();

    // E03-REQ-45: the same result on both phones.
    final totals = ours.view.view.totals;
    expect(theirs.view.view.totals, totals);
    expect(totals.reduce((a, b) => a > b ? a : b), greaterThanOrEqualTo(250));
    expect(theirs.view.view.winningTeam, ours.view.view.winningTeam);
    expect(theirs.view.view.rounds.length, ours.view.view.rounds.length);
    final won = ours.view.view.winningTeam == 0;
    expect(
      host.text(tester, 'winner'),
      won ? 'Your team wins the match' : 'The opponents win the match',
    );
    expect(
      joiner.text(tester, 'winner'),
      won ? 'The opponents win the match' : 'Your team wins the match',
    );
    for (final phone in [host, joiner]) {
      expect(phone.at('result'), findsOneWidget);
      expect(phone.at('play-again'), findsNothing);
      expect(phone.at('next-round'), findsNothing);
      expect(phone.at('failure'), findsNothing);
      expect(phone.at('back-home'), findsOneWidget);
      expect(phone.screenOn, [true]);
    }
    expect(find.text('Play again'), findsNothing);
    // E03-REQ-54: the counts stand on the phone of the host only. Bots sat
    // at the start, so there is no time to 4 players (OKR-6).
    expect(host.text(tester, 'table-drops'), 'Drops: 0, rejoins: 0');
    expect(host.at('table-seated-after'), findsNothing);
    expect(joiner.at('table-drops'), findsNothing);

    // The host goes home from the result: its table is closed. The joiner
    // still sees the result.
    await host.tap(tester, 'back-home');
    expect(host.match, findsNothing);
    expect(host.tables, findsNothing);
    expect(host.at('new-match'), findsOneWidget);
    expect(host.peripheral.advertising, isNull);
    expect(host.screenOn, [true, false]);
    await settle(tester, second);
    expect(theirs.failure, isA<TableClosed>());
    expect(joiner.match, findsOneWidget);
    expect(joiner.at('result'), findsOneWidget);
    expect(joiner.at('winner'), findsOneWidget);
    expect(joiner.at('failure'), findsNothing);
    expect(joiner.at('play-again'), findsNothing);

    await joiner.tap(tester, 'back-home');
    expect(joiner.match, findsNothing);
    expect(joiner.tables, findsNothing);
    expect(joiner.at('new-match'), findsOneWidget);
    expect(joiner.screenOn, [true, false]);
    expect(joiner.central.scanning, isNull);

    expectSavedMatchUntouched(tester, host);
    expectSavedMatchUntouched(tester, joiner);
    await end(tester);
  });

  testWidgets('E04-REQ-15: the memory helper is the setting of each phone: '
      'off at the host, "Tricks" has no "What is still out?" there; at the '
      'joiner it has', (tester) async {
    await pumpTable(
      tester,
      hostSettings: jsonEncode({
        'schema': 1,
        'language': null,
        'memoryHelper': false,
        'seatLevels': [1, 1, 1],
        'limits': <String, Object?>{},
        'targetPoints': 1000,
      }),
    );
    await host.tap(tester, 'table-start');
    for (final (phone, on) in [(host, false), (joiner, true)]) {
      await phone.tap(tester, 'tricks-button');
      expect(phone.at('tricks-panel'), findsOneWidget);
      expect(phone.at('overview'), on ? findsOneWidget : findsNothing);
      await phone.tap(tester, 'tricks-close');
    }
    await end(tester);
  });

  testWidgets('E03-REQ-45: the host leaves the match through the menu: the '
      'joiner reads that the host has closed the table, with a button home '
      'and no raw error text', (tester) async {
    await pumpTable(tester, joinerLocale: const Locale('de'));
    await host.tap(tester, 'table-start');
    expect(joiner.match, findsOneWidget);
    final theirs = joiner.session(tester);

    await host.tap(tester, 'menu-button');
    await host.tap(tester, 'leave');
    await host.tap(tester, 'leave-yes');

    expect(host.match, findsNothing);
    expect(host.tables, findsNothing);
    expect(host.at('new-match'), findsOneWidget);
    expect(host.peripheral.advertising, isNull);
    expect(
      theirs.failure,
      isA<TableClosed>().having(
        (closed) => closed.reason,
        'reason',
        TableClosedReason.endedByHost,
      ),
    );
    expect(joiner.match, findsOneWidget);
    expect(
      joiner.text(tester, 'failure'),
      'Der Gastgeber hat den Tisch geschlossen.',
    );
    expect(find.textContaining('TableClosed'), findsNothing);
    expect(find.textContaining('endedByHost'), findsNothing);
    expect(
      find.descendant(
        of: joiner.at('failure-home'),
        matching: find.text('Zum Start'),
      ),
      findsOneWidget,
    );

    await joiner.tap(tester, 'failure-home');
    expect(joiner.match, findsNothing);
    expect(joiner.tables, findsNothing);
    expect(joiner.at('new-match'), findsOneWidget);
    expect(joiner.screenOn, [true, false]);
    expectSavedMatchUntouched(tester, host);
    expectSavedMatchUntouched(tester, joiner);
    await end(tester);
  });

  testWidgets('E03-REQ-45: a table that is lost for 60 s during the match '
      'gives its own text on the phone of the joiner', (tester) async {
    await pumpTable(tester);
    await host.tap(tester, 'table-start');
    expect(joiner.match, findsOneWidget);

    host.peripheral.reachable = false;
    radio.breakConnection(joiner.central);
    await settle(tester);
    expect(joiner.at('failure'), findsNothing);
    for (var i = 0; i < 61; i++) {
      await settle(tester, second);
    }
    await tester.pumpAndSettle();

    expect(joiner.match, findsOneWidget);
    expect(
      joiner.text(tester, 'failure'),
      'The link to the table was lost. The match has ended.',
    );
    expect(find.textContaining('TableClosed'), findsNothing);
    await joiner.tap(tester, 'failure-home');
    expect(joiner.at('new-match'), findsOneWidget);
    expect(joiner.screenOn, [true, false]);
    // The host plays on: its table is open for the player (story 5).
    expect(host.match, findsOneWidget);
    expect(host.at('failure'), findsNothing);
    await end(tester);
  });

  test('INV-4: a match with a drop, a stand-in bot, a rejoin and a new '
      'player between rounds: after each step the host and each linked '
      'joiner show the same state version and the same holders, and the '
      'match goes on to its result', () async {
    final time = FakeTime();
    final phones = <TablePhone>[];
    TablePhone phone(String deviceId, String name) {
      final phone = TablePhone(
        radio,
        deviceId,
        time: time,
        name: name,
        playerId: 'aaaa00000000000${phones.length}',
        // With a pace a round does not run through in one step of the test.
        botPace: const Duration(milliseconds: 100),
      );
      phones.add(phone);
      addTearDown(phone.controller.close);
      return phone;
    }

    final berta = phone('host-1', 'Berta');
    await berta.open();
    await berta.create();
    berta.controller.setTargetPoints(1000);
    final anna = phone('phone-a', 'Anna');
    final carl = phone('phone-c', 'Carl');
    for (final joiner in [anna, carl]) {
      await joiner.open();
      await joiner.join('host-1');
    }
    berta.controller.startMatch();
    await pumpEventQueue();
    final ours = berta.controller.session!;

    void expectOneState(List<TablePhone> linked, List<SeatHolder> human) {
      for (final joiner in linked) {
        final theirs = joiner.controller.session!.view;
        expect(theirs.stateVersion, ours.view.stateVersion);
        expect(theirs.holders, ours.view.holders);
        expect(theirs.view.totals, ours.view.view.totals);
        expect(theirs.view.cardCounts, ours.view.view.cardCounts);
        expect(theirs.view.phase, ours.view.view.phase);
      }
      for (final (seat, holder) in human.indexed) {
        expect(ours.view.holders[seat], holder);
      }
    }

    // Each player rests at a round result, so that a test can act there.
    final players = <TablePhone, SeatPlayer>{};
    void plays(TablePhone phone) => players[phone] = SeatPlayer(
      phone.controller.session!,
      restAt: Phase.roundEnd,
    );
    Future<void> until(bool Function() done) async {
      for (var i = 0; i < 8000 && !done(); i++) {
        await time.elapse(const Duration(milliseconds: 10));
      }
      expect(done(), isTrue, reason: _standstill(ours));
      await pumpEventQueue();
    }

    [berta, anna, carl].forEach(plays);
    await until(() => ours.view.view.phase == Phase.playing);
    expectOneState(
      [anna, carl],
      const [HumanHolder('Berta'), HumanHolder('Anna'), HumanHolder('Carl')],
    );

    // The drop: the match stands still when it is the turn of the seat.
    berta.peripheral.reachable = false;
    radio.breakConnection(anna.central);
    await until(() => ours.view.view.seatsToAct.contains(1));
    final still = ours.view.stateVersion;
    await time.elapse(const Duration(seconds: 5));
    expect(ours.view.stateVersion, still);
    expect(anna.controller.linked, isFalse);
    expectOneState(
      [carl],
      const [
        HumanHolder('Berta'),
        HumanHolder('Anna', waiting: true),
        HumanHolder('Carl'),
      ],
    );

    // The stand-in bot: the match goes on.
    berta.controller.seatStandIn(1, rulesBotLevel);
    await pumpEventQueue();
    expect((ours.view.holders[1] as BotHolder).standInFor, 'Anna');
    expectOneState([carl], const []);
    await until(() => ours.view.stateVersion > still + 3);
    expectOneState([carl], const []);

    // The rejoin.
    berta.peripheral.reachable = true;
    await time.elapse(BleJoinerLink.retryPause);
    await until(() => anna.controller.linked);
    expectOneState(
      [anna, carl],
      const [HumanHolder('Berta'), HumanHolder('Anna'), HumanHolder('Carl')],
    );

    // A new player waits, and gets the seat of the bot between rounds.
    final dora = phone('phone-d', 'Dora');
    await dora.open();
    await dora.join('host-1');
    expect(dora.controller.session, isNull);
    await until(() => ours.view.view.phase == Phase.roundEnd);
    expectOneState([anna, carl], const []);
    final waiting = berta.controller.waitingPlayers.single;
    berta.controller.seatWaitingPlayer(waiting.id, 3);
    await pumpEventQueue();
    expect(dora.controller.stage, TableStage.match);
    expectOneState(
      [anna, carl, dora],
      const [
        HumanHolder('Berta'),
        HumanHolder('Anna'),
        HumanHolder('Carl'),
        HumanHolder('Dora'),
      ],
    );

    // The 4 players play to the result.
    for (final player in players.values) {
      player.stop();
    }
    for (final phone in phones) {
      SeatPlayer(phone.controller.session!);
    }
    await until(() => ours.view.view.phase == Phase.matchEnd);
    expectOneState([anna, carl, dora], const []);
    expect((berta.controller.drops, berta.controller.rejoins), (1, 1));
    for (final phone in phones) {
      expect(phone.controller.session!.failure, isNull);
    }
  });
}

/// Where the match stands, for a test that waited in vain.
String _standstill(GameSession session) =>
    '${session.view.view.phase}, version ${session.view.stateVersion}, '
    'to act ${session.view.view.seatsToAct}, holders ${session.view.holders}, '
    'totals ${session.view.view.totals}';
