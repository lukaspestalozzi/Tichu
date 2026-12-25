import 'dart:convert';

import 'package:flutter_test/flutter_test.dart';
import 'package:material_ui/material_ui.dart' hide Card, Table;
import 'package:shared_preferences/shared_preferences.dart';
import 'package:tichu_app/app.dart';
import 'package:tichu_app/app_bots.dart';
import 'package:tichu_app/bot_levels.dart';
import 'package:tichu_app/l10n/app_localizations.dart';
import 'package:tichu_app/level_screen.dart';
import 'package:tichu_app/match/match_screen.dart';
import 'package:tichu_app/solo.dart';
import 'package:tichu_app/storage.dart';
import 'package:tichu_bots/tichu_bots.dart';
import 'package:tichu_table/tichu_table.dart';

import 'support.dart';

/// What the app asked of the session factory: the bot levels of each new
/// match, by seat, and its target points.
class Starts {
  final bots = <Map<int, BotLevel>>[];
  final targets = <int>[];
  final sessions = <FakeGameSession>[];
}

/// Starts the app with fake sessions and returns what the app asks of the
/// session factory.
Future<Starts> pumpHome(
  WidgetTester tester, {
  Locale locale = const Locale('en'),
  List<BotLevel> levels = appBotLevels,
  Key? key,
}) async {
  // The table is as wide as on a phone only with the font of a phone.
  await tester.runAsync(loadPhoneFont);
  tester.view.physicalSize = phoneSize;
  tester.view.devicePixelRatio = 1;
  addTearDown(tester.view.reset);
  final starts = Starts();
  await tester.pumpWidget(
    TichuApp(
      key: key,
      locale: locale,
      storage: MemoryStorage(),
      botLevels: levels,
      newSession: (match, _) {
        starts.bots.add(match.bots);
        starts.targets.add(match.targetPoints);
        final session = FakeGameSession(
          sessionView(seatView(hand: 'Mah 2j 3s', turn: 1)),
        );
        starts.sessions.add(session);
        return session;
      },
    ),
  );
  await tester.pump();
  return starts;
}

Future<void> tapNewMatch(WidgetTester tester) async {
  await tester.tap(byKey('new-match'));
  await tester.pumpAndSettle();
}

void main() {
  group('E02-REQ-20 target points', () {
    testWidgets('the level screen shows the target points, 1000 at the '
        'start; a tap offers 250, 500, 1000, 1500 and 2000, and the new '
        'match gets the chosen one', (tester) async {
      final starts = await pumpHome(tester);
      await tapNewMatch(tester);
      expect(textOf(tester, 'level-target-label'), 'Target points');
      expect(textOf(tester, 'level-target-value'), '1000');
      expect(targetPointsChoices, [250, 500, 1000, 1500, 2000]);
      for (final points in targetPointsChoices) {
        expect(byKey('level-target-$points'), findsNothing);
      }

      await tester.tap(byKey('level-target'));
      await tester.pumpAndSettle();
      for (final points in targetPointsChoices) {
        expect(
          find.descendant(
            of: byKey('level-target-$points'),
            matching: find.text('$points'),
          ),
          findsOneWidget,
        );
      }
      // The present value has a tick, and no other one.
      expect(
        find.descendant(
          of: byKey('level-target-1000'),
          matching: find.byIcon(Icons.check),
        ),
        findsOneWidget,
      );
      expect(find.byIcon(Icons.check), findsOneWidget);
      await tester.tap(byKey('level-target-500'));
      await tester.pumpAndSettle();
      expect(byKey('level-target-500'), findsNothing);
      expect(textOf(tester, 'level-target-value'), '500');
      // The levels stay as they were.
      for (final place in [3, 2, 1]) {
        expect(chosenLevel(tester, place), 1);
      }

      await startMatch(tester);
      expect(starts.targets, [500]);
      expect(starts.bots, [
        {3: rulesBotLevel, 2: rulesBotLevel, 1: rulesBotLevel},
      ]);
    });
  });

  group('E02-REQ-20 target points, remembered', () {
    /// Opens the menu of the target points and taps [points].
    Future<void> chooseTarget(WidgetTester tester, int points) async {
      await tester.tap(byKey('level-target'));
      await tester.pumpAndSettle();
      await tester.tap(byKey('level-target-$points'));
      await tester.pumpAndSettle();
    }

    testWidgets('the next "New match" starts with the target points of the '
        'last started match; "Back" keeps nothing; a new start of the app '
        'has 1000 again', (tester) async {
      final starts = await pumpHome(tester, locale: const Locale('de'));
      await tapNewMatch(tester);
      expect(textOf(tester, 'level-target-label'), 'Zielpunkte');
      await chooseTarget(tester, 2000);
      await startMatch(tester);
      await leaveMatch(tester);

      await tapNewMatch(tester);
      expect(textOf(tester, 'level-target-value'), '2000');
      await chooseTarget(tester, 250);
      expect(textOf(tester, 'level-target-value'), '250');
      await tester.tap(byKey('level-back'));
      await tester.pumpAndSettle();

      await tapNewMatch(tester);
      expect(textOf(tester, 'level-target-value'), '2000');
      await startMatch(tester);
      expect(starts.targets, [2000, 2000]);

      await pumpHome(tester, key: UniqueKey());
      await tapNewMatch(tester);
      expect(textOf(tester, 'level-target-value'), '1000');
    });
  });

  group('E02-REQ-07 level choice', () {
    testWidgets('"New match" shows the level screen: one row for each '
        'level, the columns "Left", "Partner" and "Right", and all 3 seats '
        'are chosen in "Rules"', (tester) async {
      final starts = await pumpHome(tester);
      await tapNewMatch(tester);

      expect(find.byType(LevelScreen), findsOneWidget);
      expect(find.byType(MatchScreen), findsNothing);
      // No session before "Start match".
      expect(starts.bots, isEmpty);
      expect(textOf(tester, 'level-title'), 'Who sits where?');
      expect(textOf(tester, 'level-0-name'), 'Random');
      expect(textOf(tester, 'level-1-name'), 'Rules');
      expect(textOf(tester, 'level-2-name'), 'Search');
      expect(textOf(tester, 'level-3-name'), 'Search, strong');
      expect(textOf(tester, 'level-4-name'), 'Expert');
      // E02-REQ-16, E05-REQ-44: 5 rows, the weakest level at the top.
      expect(byKey('level-5'), findsNothing);
      for (final level in [1, 2, 3, 4]) {
        final before = tester.getRect(byKey('level-${level - 1}'));
        final row = tester.getRect(byKey('level-$level'));
        expect(before.bottom, lessThanOrEqualTo(row.top));
        expect(before.left, row.left);
        expect(before.width, row.width);
      }
      // The columns from left to right: left, partner, right. The choice of
      // each row lies under the name of its seat.
      var x = 0.0;
      for (final (place, name) in [(3, 'Left'), (2, 'Partner'), (1, 'Right')]) {
        expect(textOf(tester, 'level-seat-$place'), name);
        final head = tester.getRect(byKey('level-seat-$place'));
        expect(head.center.dx, greaterThan(x));
        x = head.center.dx;
        for (final level in [0, 1, 2, 3]) {
          final choice = byKey('level-$level-seat-$place');
          expect(tester.getRect(choice).center.dx, closeTo(x, 0.5));
          expect(
            find.descendant(of: byKey('level-$level'), matching: choice),
            findsOneWidget,
          );
        }
      }
      expect(
        find.descendant(of: byKey('level-back'), matching: find.text('Back')),
        findsOneWidget,
      );
      expect(
        find.descendant(
          of: byKey('level-start'),
          matching: find.text('Start match'),
        ),
        findsOneWidget,
      );
      final last = tester.getRect(byKey('level-3'));
      expect(
        tester.getRect(byKey('level-back')).top,
        greaterThanOrEqualTo(last.bottom),
      );
      expect(
        tester.getRect(byKey('level-start')).top,
        greaterThanOrEqualTo(last.bottom),
      );

      // The default: every seat in "Rules".
      for (final place in [3, 2, 1]) {
        expect(chosenLevel(tester, place), 1);
      }
    });

    testWidgets('a tap where a row and a column meet chooses this level for '
        'the seat, and no other level', (tester) async {
      await pumpHome(tester);
      await tapNewMatch(tester);

      await chooseLevel(tester, 0, 3);
      expect(
        [
          for (final place in [3, 2, 1]) chosenLevel(tester, place),
        ],
        [0, 1, 1],
      );

      // A tap on the chosen level changes nothing: a seat always has a level.
      await chooseLevel(tester, 0, 3);
      expect(chosenLevel(tester, 3), 0);

      await chooseLevel(tester, 0, 2);
      await chooseLevel(tester, 0, 1);
      expect(
        [
          for (final place in [3, 2, 1]) chosenLevel(tester, place),
        ],
        [0, 0, 0],
      );

      await chooseLevel(tester, 1, 2);
      expect(
        [
          for (final place in [3, 2, 1]) chosenLevel(tester, place),
        ],
        [0, 1, 0],
      );
    });

    testWidgets('"Start match" with Left "Random", Partner "Rules", Right '
        '"Rules": the app asks for a session with these levels at the '
        'seats 3, 2 and 1, and shows the match screen', (tester) async {
      final starts = await pumpHome(tester);
      await tapNewMatch(tester);
      await chooseLevel(tester, 0, 3);
      await startMatch(tester);

      expect(find.byType(LevelScreen), findsNothing);
      expect(find.byType(MatchScreen), findsOneWidget);
      expect(starts.bots, [
        {3: randomBotLevel, 2: rulesBotLevel, 1: rulesBotLevel},
      ]);
      // "Leave" goes to the home screen, not back to the level screen.
      await leaveMatch(tester);
      expect(find.byType(LevelScreen), findsNothing);
      expect(byKey('new-match'), findsOneWidget);
      expect(starts.sessions.single.disposed, isTrue);
    });

    testWidgets('E02-REQ-16: "Start match" with Left "Search", Partner '
        '"Search, strong", Right "Rules": the app asks for a session with '
        'these levels at the seats 3, 2 and 1', (tester) async {
      final starts = await pumpHome(tester);
      await tapNewMatch(tester);
      await chooseLevel(tester, 2, 3);
      await chooseLevel(tester, 3, 2);
      expect(
        [
          for (final place in [3, 2, 1]) chosenLevel(tester, place),
        ],
        [2, 3, 1],
      );
      await startMatch(tester);
      expect(find.byType(MatchScreen), findsOneWidget);
      expect(starts.bots, [
        {3: searchBotLevel, 2: searchStrongBotLevel, 1: rulesBotLevel},
      ]);
    });

    test('E02-REQ-16: the session of a new solo match with Left "Search", '
        'Partner "Search, strong", Right "Rules" seats the search bot with '
        'level 2 and the limits of the level at seat 3, the search bot with '
        'level 3 and the limits of the level at seat 2 and the heuristic bot '
        'at seat 1; the bot of seat s has the seed seed * 4 + s '
        '(E02-REQ-22: here "Search" has the limits 80 deals and 2 s)', () {
      final snapshots = <TableSnapshot>[];
      final session = newSoloSession((
        bots: {
          3: searchBotLevel.withLimits(
            deals: 80,
            budget: const Duration(seconds: 2),
          ),
          2: searchStrongBotLevel,
          1: rulesBotLevel,
        },
        targetPoints: 1500,
      ), snapshots.add);
      addTearDown(session.dispose);
      final seed = snapshots.first.state.setup.seed;
      expect(snapshots.first.state.setup.targetPoints, 1500);
      expect(session.seat, 0);
      expect(session.view.holders, [
        const HumanHolder(''),
        BotHolder(BotSpec(botId: 'heuristic', level: 1, seed: seed * 4 + 1)),
        BotHolder(
          BotSpec(
            botId: 'search',
            level: 3,
            seed: seed * 4 + 2,
            playouts: 200,
            budget: const Duration(seconds: 4),
          ),
        ),
        BotHolder(
          BotSpec(
            botId: 'search',
            level: 2,
            seed: seed * 4 + 3,
            playouts: 80,
            budget: const Duration(seconds: 2),
          ),
        ),
      ]);
      for (final holder in session.view.holders.whereType<BotHolder>()) {
        expect(holder.spec.information, InformationAccess.seatView);
      }
      // The saved match names the levels and their limits.
      expect(snapshots.first.holders, session.view.holders);
      final text = jsonEncode(snapshots.first.toJson());
      expect(text, contains('"level":2'));
      expect(text, contains('"playouts":80'));
      expect(text, contains('"budgetMs":2000'));
      expect(text, contains('"level":3'));
      expect(text, contains('"playouts":200'));
      expect(text, contains('"budgetMs":4000'));
      expect(TableSnapshot.fromJson(jsonDecode(text)), snapshots.first);
      expect(session.botReport!.seats.keys, [1, 2, 3]);
    });

    testWidgets('the session of a new solo match seats the random bot at '
        'the left seat and the heuristic bot at the partner seat and the '
        'right seat; the bot of seat s has the seed seed * 4 + s; the '
        'match has the chosen target points', (tester) async {
      final snapshots = <TableSnapshot>[];
      final session = newSoloSession((
        bots: {3: randomBotLevel, 2: rulesBotLevel, 1: rulesBotLevel},
        targetPoints: 500,
      ), snapshots.add);
      final seed = snapshots.first.state.setup.seed;
      // E02-REQ-20: the match has the chosen target points.
      expect(snapshots.first.state.setup.targetPoints, 500);
      expect(session.view.view.targetPoints, 500);
      expect(session.seat, 0);
      expect(session.view.holders, [
        const HumanHolder(''),
        BotHolder(BotSpec(botId: 'heuristic', level: 1, seed: seed * 4 + 1)),
        BotHolder(BotSpec(botId: 'heuristic', level: 1, seed: seed * 4 + 2)),
        BotHolder(BotSpec(botId: 'random', seed: seed * 4 + 3)),
      ]);
      // A local session has a bot report.
      expect(session.botReport!.seats.keys, [1, 2, 3]);
      expect(session.botReport!.resumed, isFalse);
      // The table stops and cancels its timer.
      session.dispose();
      await tester.pump();
    });

    testWidgets('the app as it starts on a phone: the chosen bots sit at '
        'the table of the match, and the saved match names them', (
      tester,
    ) async {
      tester.view.physicalSize = phoneSize;
      tester.view.devicePixelRatio = 1;
      addTearDown(tester.view.reset);
      SharedPreferences.setMockInitialValues({});
      await tester.pumpWidget(const TichuApp(locale: Locale('en')));
      await tapNewMatch(tester);
      await chooseLevel(tester, 0, 3);
      await startMatch(tester);
      expect(find.byType(MatchScreen), findsOneWidget);

      final preferences = await SharedPreferences.getInstance();
      final saved = TableSnapshot.fromJson(
        jsonDecode(preferences.getString(savedSoloMatchKey)!),
      );
      final seed = saved.state.setup.seed;
      expect(saved.holders, [
        const HumanHolder(''),
        BotHolder(BotSpec(botId: 'heuristic', level: 1, seed: seed * 4 + 1)),
        BotHolder(BotSpec(botId: 'heuristic', level: 1, seed: seed * 4 + 2)),
        BotHolder(BotSpec(botId: 'random', seed: seed * 4 + 3)),
      ]);
      // The 3 bots have answered "Grand Tichu?": the match runs.
      expect(saved.state.grandTichuDecided, [false, true, true, true]);
      expect(textOf(tester, 'prompt'), 'Your first 8 cards. Call Grand Tichu?');
    });

    testWidgets('a second "New match" while the app runs shows the seats '
        'as they were at the last "Start match"', (tester) async {
      final starts = await pumpHome(tester);
      await tapNewMatch(tester);
      await chooseLevel(tester, 0, 3);
      await chooseLevel(tester, 0, 1);
      await startMatch(tester);
      await leaveMatch(tester);

      await tapNewMatch(tester);
      expect(
        [
          for (final place in [3, 2, 1]) chosenLevel(tester, place),
        ],
        [0, 1, 0],
      );
      // A choice that ends with "Back" is not remembered.
      await chooseLevel(tester, 1, 3);
      await chooseLevel(tester, 0, 2);
      await tester.tap(byKey('level-back'));
      await tester.pumpAndSettle();
      await tapNewMatch(tester);
      expect(
        [
          for (final place in [3, 2, 1]) chosenLevel(tester, place),
        ],
        [0, 1, 0],
      );
      await startMatch(tester);
      expect(starts.bots, [
        {3: randomBotLevel, 2: rulesBotLevel, 1: randomBotLevel},
        {3: randomBotLevel, 2: rulesBotLevel, 1: randomBotLevel},
      ]);

      // A new start of the app: the default again.
      await pumpHome(tester, key: UniqueKey());
      await tapNewMatch(tester);
      for (final place in [3, 2, 1]) {
        expect(chosenLevel(tester, place), 1);
      }
    });

    testWidgets('"Back" and the back button of the phone lead to the home '
        'screen, and no session is made', (tester) async {
      final starts = await pumpHome(tester);
      await tapNewMatch(tester);
      await tester.tap(byKey('level-back'));
      await tester.pumpAndSettle();
      expect(find.byType(LevelScreen), findsNothing);
      expect(find.byType(MatchScreen), findsNothing);
      expect(byKey('new-match'), findsOneWidget);

      await tapNewMatch(tester);
      expect(find.byType(LevelScreen), findsOneWidget);
      await tester.binding.handlePopRoute();
      await tester.pumpAndSettle();
      expect(find.byType(LevelScreen), findsNothing);
      expect(byKey('new-match'), findsOneWidget);
      expect(starts.bots, isEmpty);
    });

    testWidgets('2 taps on "New match" in one moment open one level '
        'screen', (tester) async {
      final starts = await pumpHome(tester);
      await tester.tap(byKey('new-match'));
      await tester.tap(byKey('new-match'));
      await tester.pumpAndSettle();
      expect(find.byType(LevelScreen), findsOneWidget);
      await tester.tap(byKey('level-back'));
      await tester.pumpAndSettle();
      expect(find.byType(LevelScreen), findsNothing);
      // The next tap works again.
      await tapNewMatch(tester);
      await startMatch(tester);
      expect(starts.bots, hasLength(1));
    });

    testWidgets('a screen reader reads each choice with its level and its '
        'seat, and it can choose it', (tester) async {
      await pumpHome(tester);
      await tapNewMatch(tester);
      final handle = tester.ensureSemantics();
      for (final level in ['Random', 'Rules', 'Search', 'Search, strong']) {
        for (final seat in ['Left', 'Partner', 'Right']) {
          expect(find.bySemanticsLabel('$level, $seat'), findsOneWidget);
        }
      }
      tester.semantics.tap(find.semantics.byLabel('Random, Partner'));
      await tester.pump();
      expect(chosenLevel(tester, 2), 0);
      expect(chosenLevel(tester, 3), 1);
      handle.dispose();
    });

    testWidgets('2 taps on "Start match" in one moment start one match', (
      tester,
    ) async {
      final starts = await pumpHome(tester);
      await tapNewMatch(tester);
      await tester.tap(byKey('level-start'));
      await tester.tap(byKey('level-start'), warnIfMissed: false);
      await tester.tap(byKey('level-back'), warnIfMissed: false);
      await tester.pumpAndSettle();
      expect(starts.bots, hasLength(1));
      expect(find.byType(MatchScreen), findsOneWidget);
    });
  });

  group('E02-REQ-08, INV-2 level information', () {
    const texts = {
      'en': (
        title: 'Who sits where?',
        names: ['Random', 'Rules', 'Search', 'Search, strong'],
        plays: [
          'Plays any move the rules allow',
          'Plays by fixed rules of thumb',
          'Tries out how the cards could lie',
          'A second search level with its own limits',
        ],
        limits: 'Deals, time',
        menus: ['Deals per move, at most', 'Time per move, at most'],
        seats: ['Left', 'Partner', 'Right'],
        information: 'All bots see only what a player in their seat sees.',
        back: 'Back',
        start: 'Start match',
      ),
      'de': (
        title: 'Wer sitzt wo?',
        names: ['Zufall', 'Regeln', 'Suche', 'Suche, stark'],
        plays: [
          'Spielt irgendeinen erlaubten Zug',
          'Spielt nach festen Faustregeln',
          'Simuliert mögliche Verteilungen',
          'Zweite Suchstufe mit eigenen Grenzen',
        ],
        limits: 'Anzahl, Zeit',
        menus: ['Verteilungen pro Zug, höchstens', 'Zeit pro Zug, höchstens'],
        seats: ['Links', 'Partner', 'Rechts'],
        information:
            'Alle Bots sehen nur, was ein Spieler an ihrem Platz sieht.',
        back: 'Zurück',
        start: 'Partie starten',
      ),
    };

    for (final MapEntry(key: locale, value: text) in texts.entries) {
      testWidgets('each row names its level and says how it plays, and '
          'one line says what all bots see ($locale)', (tester) async {
        await pumpHome(tester, locale: Locale(locale));
        await tapNewMatch(tester);
        expect(textOf(tester, 'level-title'), text.title);
        for (final level in [0, 1, 2, 3]) {
          expect(textOf(tester, 'level-$level-name'), text.names[level]);
          expect(textOf(tester, 'level-$level-plays'), text.plays[level]);
          // One line for all levels: no row repeats it.
          expect(byKey('level-$level-information'), findsNothing);
        }
        expect(textOf(tester, 'level-limits'), text.limits);
        for (final (index, place) in [3, 2, 1].indexed) {
          expect(textOf(tester, 'level-seat-$place'), text.seats[index]);
        }
        expect(textOf(tester, 'level-information'), text.information);
        expect(find.text(text.back), findsOneWidget);
        expect(find.text(text.start), findsOneWidget);
        // The first line of the menu of a limit says what the limit is.
        final limits = ['deals', 'time'];
        for (var i = 0; i < limits.length; i++) {
          await tester.tap(byKey('level-3-${limits[i]}'));
          await tester.pumpAndSettle();
          expect(textOf(tester, 'level-3-${limits[i]}-title'), text.menus[i]);
          await tester.tapAt(const Offset(4, 4));
          await tester.pumpAndSettle();
          expect(byKey('level-3-${limits[i]}-title'), findsNothing);
        }
      });
    }

    testWidgets('E02-REQ-22: the rows of the 2 search levels show their '
        'limits, 40 deals and 1 s, 200 deals and 4 s, and the other rows '
        'show none; a tap on a limit offers the choices; the new match gets '
        'the level with the chosen limits', (tester) async {
      final starts = await pumpHome(tester);
      await tapNewMatch(tester);
      for (final level in [0, 1]) {
        expect(byKey('level-$level-deals'), findsNothing);
        expect(byKey('level-$level-time'), findsNothing);
      }
      expect(textOf(tester, 'level-2-deals-value'), '40');
      expect(textOf(tester, 'level-2-time-value'), '1 s');
      expect(textOf(tester, 'level-3-deals-value'), '200');
      expect(textOf(tester, 'level-3-time-value'), '4 s');

      await tester.tap(byKey('level-2-deals'));
      await tester.pumpAndSettle();
      expect(textOf(tester, 'level-2-deals-title'), 'Deals per move, at most');
      for (final deals in searchDealsChoices) {
        expect(
          find.descendant(
            of: byKey('level-2-deals-$deals'),
            matching: find.text('$deals'),
          ),
          findsOneWidget,
        );
      }
      await tester.tap(byKey('level-2-deals-80'));
      await tester.pumpAndSettle();
      expect(byKey('level-2-deals-80'), findsNothing);
      expect(textOf(tester, 'level-2-deals-value'), '80');
      // The menu now has its tick at the new value, for a screen reader
      // too. The limit says its level.
      final handle = tester.ensureSemantics();
      expect(find.byTooltip('Search, Deals per move, at most'), findsOneWidget);
      await tester.tap(byKey('level-2-deals'));
      await tester.pumpAndSettle();
      for (final deals in searchDealsChoices) {
        final entry = byKey('level-2-deals-$deals');
        expect(
          find.descendant(of: entry, matching: find.byIcon(Icons.check)),
          deals == 80 ? findsOneWidget : findsNothing,
        );
        expect(
          tester.getSemantics(
            find.descendant(of: entry, matching: find.text('$deals')),
          ),
          isSemantics(isSelected: deals == 80),
        );
      }
      handle.dispose();
      await tester.tap(byKey('level-2-deals-80'));
      await tester.pumpAndSettle();

      await tester.tap(byKey('level-2-time'));
      await tester.pumpAndSettle();
      expect(textOf(tester, 'level-2-time-title'), 'Time per move, at most');
      const times = {500: '0.5 s', 1000: '1 s', 2000: '2 s', 4000: '4 s'};
      for (final MapEntry(key: milliseconds, value: text) in times.entries) {
        expect(
          find.descendant(
            of: byKey('level-2-time-$milliseconds'),
            matching: find.text(text),
          ),
          findsOneWidget,
        );
      }
      await tester.tap(byKey('level-2-time-2000'));
      await tester.pumpAndSettle();
      expect(textOf(tester, 'level-2-time-value'), '2 s');
      // The other limits stay.
      expect(textOf(tester, 'level-2-deals-value'), '80');
      expect(textOf(tester, 'level-3-deals-value'), '200');
      expect(textOf(tester, 'level-3-time-value'), '4 s');
      // A limit chooses no seat.
      for (final place in [3, 2, 1]) {
        expect(chosenLevel(tester, place), 1);
      }

      await chooseLevel(tester, 2, 3);
      await chooseLevel(tester, 3, 2);
      await startMatch(tester);
      final bots = starts.bots.single;
      expect(bots.keys, [3, 2, 1]);
      expect(
        bots[3]!.spec(7),
        const BotSpec(
          botId: SearchBot.id,
          level: 2,
          seed: 7,
          playouts: 80,
          budget: Duration(seconds: 2),
        ),
      );
      expect(bots[2], searchStrongBotLevel);
      expect(bots[1], rulesBotLevel);
    });

    testWidgets('E02-REQ-22: the app remembers the limits of a started '
        'match while it runs, and drops limits that the player changed '
        'before "Back"', (tester) async {
      final starts = await pumpHome(tester);
      await tapNewMatch(tester);
      await tester.tap(byKey('level-3-deals'));
      await tester.pumpAndSettle();
      await tester.tap(byKey('level-3-deals-800'));
      await tester.pumpAndSettle();
      await chooseLevel(tester, 3, 2);
      await startMatch(tester);
      await leaveMatch(tester);

      await tapNewMatch(tester);
      expect(textOf(tester, 'level-3-deals-value'), '800');
      expect(textOf(tester, 'level-3-time-value'), '4 s');
      expect(textOf(tester, 'level-2-deals-value'), '40');
      // The seats are where they were, also the seat of the changed level.
      expect(
        [
          for (final place in [3, 2, 1]) chosenLevel(tester, place),
        ],
        [1, 3, 1],
      );
      await tester.tap(byKey('level-3-time'));
      await tester.pumpAndSettle();
      await tester.tap(byKey('level-3-time-500'));
      await tester.pumpAndSettle();
      expect(textOf(tester, 'level-3-time-value'), '0.5 s');
      await tester.tap(byKey('level-back'));
      await tester.pumpAndSettle();

      await tapNewMatch(tester);
      expect(textOf(tester, 'level-3-deals-value'), '800');
      expect(textOf(tester, 'level-3-time-value'), '4 s');
      await startMatch(tester);
      expect(starts.bots.last[2]!.deals, 800);
      expect(starts.bots.last[2]!.budget, const Duration(seconds: 4));
    });

    test('E02-REQ-16, E02-REQ-23: the levels of the app are "Random", '
        '"Rules", "Search", "Search, strong" and "Expert", with the bots '
        'and the declared information of the bot specifications that a solo '
        'match seats for them', () {
      expect(appBotLevels, [
        randomBotLevel,
        rulesBotLevel,
        searchBotLevel,
        searchStrongBotLevel,
        expertBotLevel,
      ]);
      expect([for (final level in appBotLevels) level.level], [0, 1, 2, 3, 4]);
      expect(defaultBotLevel, rulesBotLevel);
      expect(botSeatPlaces, [3, 2, 1]);
      for (final level in appBotLevels) {
        final spec = level.spec(41);
        expect(spec.botId, level.botId);
        expect(spec.level, level.level);
        expect(spec.seed, 41);
        expect(spec.information, level.information);
        expect(spec.budget, level.budget);
        expect(spec.playouts, level.deals);
        expect(createBot(spec).spec, spec);
        expect(createAppBot(spec).spec, spec);
        // The table snapshot of a match carries the whole specification.
        expect(BotSpec.fromJson(jsonDecode(jsonEncode(spec.toJson()))), spec);
      }
      expect(randomBotLevel.botId, RandomBot.id);
      expect(rulesBotLevel.botId, HeuristicBot.id);
      expect(randomBotLevel.budget, isNull);
      expect(rulesBotLevel.budget, isNull);
      expect(randomBotLevel.deals, isNull);
      expect(rulesBotLevel.deals, isNull);
    });

    test('E02-REQ-16: the 2 search levels are the search bot, and they '
        'differ only in their 2 limits: 40 deals and 1 s, 200 deals and '
        '4 s', () {
      expect(searchBotLevel.botId, SearchBot.id);
      expect(searchStrongBotLevel.botId, SearchBot.id);
      expect(searchBotLevel.information, searchStrongBotLevel.information);
      expect(searchBotLevel.deals, 40);
      expect(searchBotLevel.budget, const Duration(seconds: 1));
      expect(searchStrongBotLevel.deals, 200);
      expect(searchStrongBotLevel.budget, const Duration(seconds: 4));
      // The level number names the level on the screens.
      expect(searchBotLevel.level, 2);
      expect(searchStrongBotLevel.level, 3);
      final weak = searchBotLevel.spec(7).toJson();
      final strong = searchStrongBotLevel.spec(7).toJson();
      expect(weak.keys, strong.keys);
      expect(
        [
          for (final key in weak.keys)
            if (weak[key] != strong[key]) key,
        ],
        ['level', 'playouts', 'budgetMs'],
      );
    });

    test('E02-REQ-23: the level "Expert" is the expert bot with the '
        'seat view and its own 2 limits: 200 deals and 2 s', () {
      expect(expertBotLevel.botId, ExpertBot.id);
      expect(expertBotLevel.level, 4);
      expect(expertBotLevel.information, InformationAccess.seatView);
      expect(expertBotLevel.deals, 200);
      expect(expertBotLevel.budget, const Duration(seconds: 2));
      expect(expertBotLevel.hasLimits, isTrue);
      // The level screen offers both limits.
      expect(searchDealsChoices, contains(expertBotLevel.deals));
      expect(searchBudgetChoices, contains(expertBotLevel.budget));
      for (final locale in AppLocalizations.supportedLocales) {
        final l10n = lookupAppLocalizations(locale);
        expect(expertBotLevel.plays(l10n), l10n.levelExpertPlays);
      }
    });

    test('E02-REQ-22: the limits that the level screen offers hold the '
        'limits of the 2 search levels, and the table gives a request a '
        'budget that is not shorter than the longest time limit', () {
      expect(searchDealsChoices, [20, 40, 80, 200, 400, 800]);
      expect(searchBudgetChoices, const [
        Duration(milliseconds: 500),
        Duration(seconds: 1),
        Duration(seconds: 2),
        Duration(seconds: 4),
      ]);
      for (final level in [searchBotLevel, searchStrongBotLevel]) {
        expect(searchDealsChoices, contains(level.deals));
        expect(searchBudgetChoices, contains(level.budget));
      }
      expect(
        searchBudgetChoices.last,
        lessThanOrEqualTo(Table.defaultBotBudget),
      );
    });

    test('E02-REQ-22: a level with other limits is the same level with '
        'these limits in its bot specification', () {
      final level = searchBotLevel.withLimits(
        deals: 80,
        budget: const Duration(seconds: 2),
      );
      expect(level.level, searchBotLevel.level);
      expect(level.botId, searchBotLevel.botId);
      expect(level.information, searchBotLevel.information);
      expect(level.deals, 80);
      expect(level.budget, const Duration(seconds: 2));
      expect(
        level.spec(7),
        const BotSpec(
          botId: SearchBot.id,
          level: 2,
          seed: 7,
          playouts: 80,
          budget: Duration(seconds: 2),
        ),
      );
      for (final locale in AppLocalizations.supportedLocales) {
        final l10n = lookupAppLocalizations(locale);
        expect(level.plays(l10n), searchBotLevel.plays(l10n));
      }
    });

    testWidgets('the screen has a row for each level of its list and a '
        'seat of a level that the list does not hold starts in the last '
        'row', (tester) async {
      // 2 levels that are not the levels of the app. "Rules", the level of
      // each seat at the start, is not in the list.
      final levels = [
        BotLevel(level: 2, botId: SearchBot.id, plays: (_) => 'Thinks.'),
        BotLevel(level: 3, botId: SearchBot.id, plays: (_) => 'Thinks long.'),
      ];
      final starts = await pumpHome(tester, levels: levels);
      await tapNewMatch(tester);
      expect(byKey('level-0'), findsNothing);
      expect(byKey('level-1'), findsNothing);
      expect(textOf(tester, 'level-2-name'), 'Search');
      expect(textOf(tester, 'level-3-name'), 'Search, strong');
      expect(textOf(tester, 'level-3-plays'), 'Thinks long.');
      for (final place in [3, 2, 1]) {
        expect(chosenLevel(tester, place, levels: [2, 3]), 3);
      }
      await chooseLevel(tester, 2, 2);
      await startMatch(tester);
      expect(starts.bots.single, {3: levels[1], 2: levels[0], 1: levels[1]});
    });
  });
}
