import 'dart:async';
import 'dart:convert';
import 'dart:io';

import 'package:flutter_test/flutter_test.dart';
import 'package:material_ui/material_ui.dart';
import 'package:tichu_app/app.dart';
import 'package:tichu_app/app_log.dart';
import 'package:tichu_app/ble/bluetooth_parts.dart';
import 'package:tichu_app/bot_levels.dart';
import 'package:tichu_app/level_screen.dart';
import 'package:tichu_app/match/match_screen.dart';
import 'package:tichu_app/solo.dart';
import 'package:tichu_app/storage.dart';
import 'package:tichu_app/table/tables_screen.dart';
import 'package:tichu_bots/tichu_bots.dart';
import 'package:tichu_engine/tichu_engine.dart' show Phase, RoundResult;
import 'package:tichu_table/tichu_table.dart';

import 'ble/fake_ble.dart';
import 'support.dart';
import 'table/table_support.dart';

/// The stored settings of story 1 of E04 on the screens: the app remembers
/// the match choices and the player after a restart.
void main() {
  /// "Search" with 80 deals and 2 s at the left seat, "Random" at the
  /// partner, "Rules" at the right seat, 500 target points.
  final stored = jsonEncode({
    'schema': 1,
    'language': null,
    'memoryHelper': true,
    'seatLevels': [2, 0, 1],
    'limits': {
      '2': {'deals': 80, 'budgetMs': 2000},
      '3': {'deals': 200, 'budgetMs': 4000},
      '4': {'deals': 200, 'budgetMs': 2000},
    },
    'targetPoints': 500,
  });

  late FakeRadio radio;
  late List<NewMatch> matches;
  late FakeGameSession session;

  setUp(() {
    radio = FakeRadio();
    matches = [];
  });

  /// Starts the app on [storage]: a new app each time. A new match has a
  /// fake session, and "Continue" shows [session].
  Future<void> pumpApp(WidgetTester tester, AppStorage storage) async {
    // The rows of the levels fit the screen only with the font of a phone.
    await tester.runAsync(loadPhoneFont);
    tester.view.physicalSize = phoneSize;
    tester.view.devicePixelRatio = 1;
    addTearDown(tester.view.reset);
    // An app that ran before ends first: its search uses the same radio.
    await tester.pumpWidget(const SizedBox());
    await settle(tester);
    await tester.pumpWidget(
      TichuApp(
        key: UniqueKey(),
        storage: storage,
        locale: const Locale('en'),
        newSession: (match, _) {
          matches.add(match);
          return FakeGameSession(
            sessionView(seatView(hand: 'Mah 2j 3s', turn: 1)),
          );
        },
        resumeSession: (_, _) => session,
        bluetooth: BluetoothParts(
          peripheral: radio.peripheral('this-phone'),
          central: radio.central('this-phone'),
          keepScreenOn: (_) async {},
        ),
      ),
    );
    await tester.pumpAndSettle();
  }

  Future<void> tap(WidgetTester tester, String key) async {
    await tester.tap(byKey(key));
    await tester.pumpAndSettle();
    await settle(tester);
  }

  /// Ends the app: no timer of a table is left.
  Future<void> end(WidgetTester tester) async {
    await tester.pumpWidget(const SizedBox());
    await settle(tester);
    await settle(tester);
  }

  /// What "Who sits where?" shows: the level of the seats left, partner and
  /// right, the limits of the 2 search levels, and the target points.
  (List<int>, List<String>, String) shown(WidgetTester tester) => (
    [
      for (final place in [3, 2, 1]) chosenLevel(tester, place),
    ],
    [
      for (final level in [2, 3])
        for (final limit in ['deals', 'time'])
          textOf(tester, 'level-$level-$limit-value'),
    ],
    textOf(tester, 'level-target-value'),
  );

  const presetLimits = ['40', '1 s', '200', '4 s'];
  const firstStart = ([1, 1, 1], presetLimits, '1000');
  const storedChoices = ([2, 0, 1], ['80', '2 s', '200', '4 s'], '500');

  /// "Who sits where?" shows the stored choices of [stored], or [expected].
  void expectShown(WidgetTester tester, [Object expected = storedChoices]) {
    final (levels, limits, points) =
        expected as (List<int>, List<String>, String);
    final now = shown(tester);
    expect(now.$1, levels);
    expect(now.$2, limits);
    expect(now.$3, points);
  }

  /// Makes the choices of [stored] on "Who sits where?".
  Future<void> choose(WidgetTester tester) async {
    await chooseLevel(tester, 2, 3);
    await chooseLevel(tester, 0, 2);
    await tap(tester, 'level-2-deals');
    await tap(tester, 'level-2-deals-80');
    await tap(tester, 'level-2-time');
    await tap(tester, 'level-2-time-2000');
    await tap(tester, 'level-target');
    await tap(tester, 'level-target-500');
  }

  Iterable<String> settingsLines(int before) =>
      appLog.lines.skip(before).where((line) => line.contains('settings: '));

  testWidgets('E04-REQ-01, E04-REQ-02, E04-REQ-03: the first start shows the '
      'first-start values; after "Start match" a new app on the same storage '
      'shows the levels, the limits and the target points of the '
      'match', (tester) async {
    final storage = MemoryStorage();
    await pumpApp(tester, storage);
    await tap(tester, 'new-match');
    expectShown(tester, firstStart);
    await choose(tester);
    expect(storage.values, isEmpty);
    await startMatch(tester);
    expect(find.byType(MatchScreen), findsOneWidget);
    expect(storage.values.keys, [settingsKey]);
    expect(jsonDecode(storage.values[settingsKey]!), jsonDecode(stored));

    await pumpApp(tester, storage);
    await tap(tester, 'new-match');
    expectShown(tester);
    // The next match has these choices.
    await startMatch(tester);
    final match = matches.last;
    expect(match.targetPoints, 500);
    expect(
      match.bots[3]!.spec(7),
      const BotSpec(
        botId: SearchBot.id,
        level: 2,
        seed: 7,
        playouts: 80,
        budget: Duration(seconds: 2),
      ),
    );
    expect(match.bots[2], randomBotLevel);
    expect(match.bots[1], rulesBotLevel);
  });

  testWidgets('E04-REQ-01: changed choices and "Back" store nothing, with '
      'the button and with the back button of the phone', (tester) async {
    final storage = MemoryStorage({settingsKey: stored});
    await pumpApp(tester, storage);
    for (final button in [true, false]) {
      await tap(tester, 'new-match');
      await chooseLevel(tester, 3, 3);
      await tap(tester, 'level-3-deals');
      await tap(tester, 'level-3-deals-800');
      await tap(tester, 'level-target');
      await tap(tester, 'level-target-2000');
      if (button) {
        await tap(tester, 'level-back');
      } else {
        await tester.binding.handlePopRoute();
        await tester.pumpAndSettle();
      }
      expect(storage.values, {settingsKey: stored});
    }
    await pumpApp(tester, storage);
    await tap(tester, 'new-match');
    expectShown(tester);
  });

  testWidgets('E04-REQ-01: "Play again" after a continued match with other '
      'bots stores nothing', (tester) async {
    late TableSnapshot saved;
    newSoloSession((
      bots: {for (final place in botSeatPlaces) place: randomBotLevel},
      targetPoints: 250,
    ), (snapshot) => saved = snapshot).dispose();
    final storage = MemoryStorage({
      settingsKey: stored,
      savedSoloMatchKey: jsonEncode(saved.toJson()),
    });
    final holders = botHolders(
      randomBotLevel.spec(3),
      randomBotLevel.spec(2),
      randomBotLevel.spec(1),
    );
    session = FakeGameSession(
      sessionView(seatView(hand: 'Mah', turn: 0), holders: holders),
    );
    await pumpApp(tester, storage);
    await tap(tester, 'continue-match');
    session.publish(
      sessionView(
        seatView(
          phase: Phase.matchEnd,
          cardCounts: [0, 5, 0, 7],
          finishOrder: [0, 2],
          result: const RoundResult(
            cardPoints: [200, 0],
            callPoints: [0, 0],
            doubleVictory: true,
          ),
          totals: [300, 100],
          targetPoints: 250,
        ),
        holders: holders,
      ),
    );
    await tester.pumpAndSettle();
    await tap(tester, 'play-again');
    expect(matches.single.bots[3]!.level, 0);
    expect(matches.single.targetPoints, 250);
    expect(storage.values[settingsKey], stored);

    storage.values.remove(savedSoloMatchKey);
    await pumpApp(tester, storage);
    await tap(tester, 'new-match');
    expectShown(tester);
  });

  group('the storage has not answered yet', () {
    testWidgets('E04-REQ-02: "New match" waits, also for 2 taps, and opens '
        'one "Who sits where?" with the stored choices', (tester) async {
      final storage = TestStorage({settingsKey: stored});
      final gate = storage.gates[settingsKey] = Completer<void>();
      await pumpApp(tester, storage);
      await tap(tester, 'new-match');
      await tap(tester, 'new-match');
      expect(find.byType(LevelScreen), findsNothing);
      gate.complete();
      await tester.pumpAndSettle();
      expectShown(tester);
      await tap(tester, 'level-back');
      expect(find.byType(LevelScreen), findsNothing);
      expect(byKey('new-match'), findsOneWidget);
    });

    testWidgets('E04-REQ-04: "Play with friends" waits, also for 2 taps, and '
        'the table has the levels with the stored limits', (tester) async {
      final storage = TestStorage({
        settingsKey: stored,
        playerRecordKey: playerText('aaaa000000000000', 'Anna'),
      });
      final gate = storage.gates[settingsKey] = Completer<void>();
      await pumpApp(tester, storage);
      await tap(tester, 'play-with-friends');
      await tap(tester, 'play-with-friends');
      expect(find.byType(TablesScreen), findsNothing);
      gate.complete();
      await tester.pumpAndSettle();
      await settle(tester);
      expect(find.byType(TablesScreen), findsOneWidget);
      await tap(tester, 'table-create');
      await tap(tester, 'table-seat-2');
      await tap(tester, 'seat-level-2');
      await tap(tester, 'table-seat-2');
      expect(
        textOf(tester, 'seat-sheet-limits'),
        'At most 80 deals and 2 s per move.',
      );
      await end(tester);
    });

    testWidgets('E04-REQ-04: "Back to the table" waits, and the screen gets '
        'the levels with the stored limits', (tester) async {
      final storage = TestStorage({
        settingsKey: stored,
        playerRecordKey: playerText('aaaa000000000000', 'Anna'),
        tableRejoinKey: '{"schema": 1, "deviceId": "host-1", "name": "Berta"}',
      });
      final gate = storage.gates[settingsKey] = Completer<void>();
      await pumpApp(tester, storage);
      await tap(tester, 'rejoin-back');
      expect(find.byType(TablesScreen), findsNothing);
      gate.complete();
      await tester.pumpAndSettle();
      await settle(tester);
      expect(textOf(tester, 'tables-rejoin'), 'Looking for Berta’s table …');
      final levels = tester
          .widget<TablesScreen>(find.byType(TablesScreen))
          .levels;
      expect(
        (levels[2].deals, levels[2].budget),
        (80, const Duration(seconds: 2)),
      );
      await end(tester);
    });

    testWidgets('a tap that waits is faster than the offer of a table: the '
        'offer stays for the next start', (tester) async {
      final storage = TestStorage({
        settingsKey: stored,
        tableRejoinKey: '{"schema": 1, "deviceId": "host-1", "name": "Berta"}',
      });
      final settings = storage.gates[settingsKey] = Completer<void>();
      final rejoin = storage.gates[tableRejoinKey] = Completer<void>();
      await pumpApp(tester, storage);
      await tap(tester, 'new-match');
      rejoin.complete();
      await tester.pumpAndSettle();
      expect(byKey('rejoin-offer'), findsNothing);
      settings.complete();
      await tester.pumpAndSettle();
      expectShown(tester);
      expect(storage.inner.values.keys, contains(tableRejoinKey));
    });

    testWidgets('a player who goes to another screen while "New match" waits '
        'stays there', (tester) async {
      final storage = TestStorage({settingsKey: stored});
      final gate = storage.gates[settingsKey] = Completer<void>();
      await pumpApp(tester, storage);
      await tap(tester, 'new-match');
      await tap(tester, 'link-test');
      gate.complete();
      await tester.pumpAndSettle();
      expect(find.byType(LevelScreen), findsNothing);
      await tap(tester, 'link-test-back');
      await tap(tester, 'new-match');
      expectShown(tester);
    });

    testWidgets('a read of the settings that throws: a tap before it opens '
        'the first-start values, and the app log has one '
        'line', (tester) async {
      final before = appLog.lines.length;
      final storage = TestStorage({settingsKey: stored})
        ..failing.add(settingsKey);
      final gate = storage.gates[settingsKey] = Completer<void>();
      await pumpApp(tester, storage);
      await tap(tester, 'new-match');
      gate.complete();
      await tester.pumpAndSettle();
      expectShown(tester, firstStart);
      expect(settingsLines(before), hasLength(1));
      expect(tester.takeException(), isNull);
    });
  });

  group('E04-REQ-15 the memory helper', () {
    /// [stored] with the memory helper off.
    final off = jsonEncode({
      ...jsonDecode(stored) as Map<String, Object?>,
      'memoryHelper': false,
    });

    /// Opens "Tricks" and closes it: the sheet has the overview only with
    /// the memory helper [on].
    Future<void> expectHelper(WidgetTester tester, {required bool on}) async {
      await tap(tester, 'tricks-button');
      expect(byKey('tricks-panel'), findsOneWidget);
      expect(byKey('overview'), on ? findsOneWidget : findsNothing);
      await tap(tester, 'tricks-close');
    }

    /// A saved solo match for the storage. "Continue" shows [session], a
    /// match that has just begun.
    Map<String, String> savedMatch() {
      late TableSnapshot saved;
      newSoloSession((
        bots: {for (final place in botSeatPlaces) place: randomBotLevel},
        targetPoints: 250,
      ), (snapshot) => saved = snapshot).dispose();
      session = FakeGameSession(sessionView(seatView(hand: 'Mah', turn: 0)));
      return {savedSoloMatchKey: jsonEncode(saved.toJson())};
    }

    testWidgets('off: a new match, a continued match and "Play again" have '
        'it off', (tester) async {
      final storage = MemoryStorage({settingsKey: off});
      await pumpApp(tester, storage);
      await tap(tester, 'new-match');
      await startMatch(tester);
      await expectHelper(tester, on: false);

      storage.values.addAll(savedMatch());
      await pumpApp(tester, storage);
      await tap(tester, 'continue-match');
      await expectHelper(tester, on: false);
      session.publish(
        sessionView(
          seatView(
            phase: Phase.matchEnd,
            finishOrder: [0, 2],
            result: const RoundResult(
              cardPoints: [200, 0],
              callPoints: [0, 0],
              doubleVictory: true,
            ),
            totals: [300, 100],
            targetPoints: 250,
          ),
        ),
      );
      await tester.pumpAndSettle();
      await tap(tester, 'play-again');
      await expectHelper(tester, on: false);
    });

    testWidgets('switched off on the settings screen: the next match has it '
        'off', (tester) async {
      await pumpApp(tester, MemoryStorage());
      await tap(tester, 'new-match');
      await startMatch(tester);
      await expectHelper(tester, on: true);
      await leaveMatch(tester);
      await tap(tester, 'open-settings');
      await tap(tester, 'memory-helper-switch');
      await tap(tester, 'settings-back');
      await tap(tester, 'new-match');
      await startMatch(tester);
      await expectHelper(tester, on: false);
    });

    testWidgets('E04-REQ-26: "Continue" waits for the settings, also for 2 '
        'taps, and opens one match', (tester) async {
      final storage = TestStorage({settingsKey: off, ...savedMatch()});
      final gate = storage.gates[settingsKey] = Completer<void>();
      await pumpApp(tester, storage);
      await tap(tester, 'continue-match');
      await tap(tester, 'continue-match');
      expect(find.byType(MatchScreen), findsNothing);
      gate.complete();
      await tester.pumpAndSettle();
      await expectHelper(tester, on: false);
      await leaveMatch(tester);
      expect(byKey('continue-match'), findsOneWidget);
    });
  });

  testWidgets('a write of the settings that throws: the match starts, the app '
      'log has one line, and the choices stay for this run of the '
      'app', (tester) async {
    final before = appLog.lines.length;
    final storage = TestStorage();
    await pumpApp(tester, storage);
    storage.failing.add(settingsKey);
    await tap(tester, 'new-match');
    await choose(tester);
    await startMatch(tester);
    expect(find.byType(MatchScreen), findsOneWidget);
    expect(settingsLines(before), hasLength(1));
    expect(tester.takeException(), isNull);
    await leaveMatch(tester);
    await tap(tester, 'new-match');
    expectShown(tester);
  });

  testWidgets('E04-REQ-06: unreadable settings: "Who sits where?" has the '
      'first-start values, the value is gone, and the next "Start match" '
      'stores settings again', (tester) async {
    final before = appLog.lines.length;
    final storage = MemoryStorage({settingsKey: '{"schema": 2}'});
    await pumpApp(tester, storage);
    expect(storage.values, isEmpty);
    expect(settingsLines(before), hasLength(1));
    await tap(tester, 'new-match');
    expectShown(tester, firstStart);
    await choose(tester);
    await startMatch(tester);
    expect(jsonDecode(storage.values[settingsKey]!), jsonDecode(stored));
  });

  testWidgets('E04-REQ-05: a name given at the first table: a new app on the '
      'same storage creates a table with the same player and no name '
      'sheet', (tester) async {
    final storage = MemoryStorage();
    await pumpApp(tester, storage);
    await tap(tester, 'play-with-friends');
    await tap(tester, 'table-create');
    await tester.enterText(byKey('name-field'), 'Anna');
    await tester.pump();
    await tap(tester, 'name-confirm');
    final player = storedPlayer(storage)!;
    expect(player.name, 'Anna');
    expect(storage.values.keys, [playerRecordKey]);

    await pumpApp(tester, storage);
    await tap(tester, 'play-with-friends');
    await tap(tester, 'table-create');
    expect(byKey('name-sheet'), findsNothing);
    expect(textOf(tester, 'table-seat-0-name'), 'Anna');
    expect(storedPlayer(storage), player);
    await end(tester);
  });

  testWidgets('E04-REQ-08: an unreadable player record: the next table asks '
      'for the name, the player has a new id, and the app log has one '
      'line', (tester) async {
    final before = appLog.lines.length;
    final storage = MemoryStorage({
      playerRecordKey: jsonEncode({
        'schema': 2,
        'id': 'aaaa000000000000',
        'name': 'Anna',
      }),
    });
    await pumpApp(tester, storage);
    await tap(tester, 'play-with-friends');
    await tap(tester, 'table-create');
    expect(byKey('name-sheet'), findsOneWidget);
    final player = storedPlayer(storage)!;
    expect(player.id, isNot('aaaa000000000000'));
    expect(player.name, isNull);
    expect(
      appLog.lines.skip(before).where((line) => line.contains('player record')),
      hasLength(1),
    );
    await end(tester);
  });

  test('AD-6: the match screens import neither the settings nor the '
      'storage', () {
    final files = Directory('lib/match')
        .listSync(recursive: true)
        .whereType<File>();
    expect(files, isNotEmpty);
    for (final file in files) {
      expect(
        file.readAsStringSync(),
        isNot(contains(RegExp(r'import .*(settings|storage)\.dart'))),
        reason: file.path,
      );
    }
  });
}
