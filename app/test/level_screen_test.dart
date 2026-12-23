import 'dart:convert';

import 'package:flutter_test/flutter_test.dart';
import 'package:material_ui/material_ui.dart' hide Card;
import 'package:shared_preferences/shared_preferences.dart';
import 'package:tichu_app/app.dart';
import 'package:tichu_app/bot_levels.dart';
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

/// True when the card of the bot level [level] has the marked look.
bool isMarked(WidgetTester tester, int level) {
  final card = byKey('level-$level');
  final scheme = Theme.of(tester.element(card)).colorScheme;
  final material = tester.widget<Material>(card);
  final border = (material.shape! as RoundedRectangleBorder).side;
  final marked = material.color == scheme.primaryContainer;
  expect(
    material.color,
    marked ? scheme.primaryContainer : scheme.surfaceContainerLow,
  );
  expect(border.color, marked ? scheme.primary : scheme.outlineVariant);
  expect(border.width, marked ? 2 : 1);
  return marked;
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
      await tester.tap(byKey('leave'));
      await tester.pumpAndSettle();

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
    testWidgets('"New match" shows the level screen: one card for each '
        'level, in each card the rows "Left", "Partner" and "Right", and '
        'all 3 seats are chosen in "Rules"', (tester) async {
      final starts = await pumpHome(tester);
      await tapNewMatch(tester);

      expect(find.byType(LevelScreen), findsOneWidget);
      expect(find.byType(MatchScreen), findsNothing);
      // No session before "Start match".
      expect(starts.bots, isEmpty);
      expect(
        textOf(tester, 'level-title'),
        'New match: which bot in which seat?',
      );
      expect(textOf(tester, 'level-0-name'), 'Random');
      expect(textOf(tester, 'level-1-name'), 'Rules');
      // The cards lie side by side, the weakest level on the left.
      final random = tester.getRect(byKey('level-0'));
      final rules = tester.getRect(byKey('level-1'));
      expect(random.right, lessThan(rules.left));
      expect(random.top, rules.top);
      expect(random.size, rules.size);
      for (final level in [0, 1]) {
        // The rows from top to bottom: left, partner, right.
        final rows = [
          for (final place in [3, 2, 1]) byKey('level-$level-seat-$place'),
        ];
        final texts = ['Left', 'Partner', 'Right'];
        for (var i = 0; i < rows.length; i++) {
          expect(
            find.descendant(of: rows[i], matching: find.text(texts[i])),
            findsOneWidget,
          );
          expect(
            find.descendant(of: byKey('level-$level'), matching: rows[i]),
            findsOneWidget,
          );
          if (i > 0) {
            expect(
              tester.getRect(rows[i]).top,
              greaterThanOrEqualTo(tester.getRect(rows[i - 1]).bottom),
            );
          }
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
      final cards = tester.getRect(byKey('level-0'));
      expect(
        tester.getRect(byKey('level-back')).top,
        greaterThanOrEqualTo(cards.bottom),
      );
      expect(
        tester.getRect(byKey('level-start')).top,
        greaterThanOrEqualTo(cards.bottom),
      );

      // The default: every seat in "Rules", and only that card is marked.
      for (final place in [3, 2, 1]) {
        expect(chosenLevel(tester, place), 1);
      }
      expect(isMarked(tester, 0), isFalse);
      expect(isMarked(tester, 1), isTrue);
    });

    testWidgets('a tap on the row of a seat chooses the seat in this card '
        'and in no other card, and a card with a chosen seat is marked', (
      tester,
    ) async {
      await pumpHome(tester);
      await tapNewMatch(tester);

      await chooseLevel(tester, 0, 3);
      expect(
        [
          for (final place in [3, 2, 1]) chosenLevel(tester, place),
        ],
        [0, 1, 1],
      );
      expect(isMarked(tester, 0), isTrue);
      expect(isMarked(tester, 1), isTrue);

      // A tap on the chosen row changes nothing: a seat always has a level.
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
      expect(isMarked(tester, 0), isTrue);
      expect(isMarked(tester, 1), isFalse);

      await chooseLevel(tester, 1, 2);
      expect(
        [
          for (final place in [3, 2, 1]) chosenLevel(tester, place),
        ],
        [0, 1, 0],
      );
      expect(isMarked(tester, 1), isTrue);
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
      await tester.tap(byKey('leave'));
      await tester.pumpAndSettle();
      expect(find.byType(LevelScreen), findsNothing);
      expect(byKey('new-match'), findsOneWidget);
      expect(starts.sessions.single.disposed, isTrue);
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
      expect(textOf(tester, 'prompt'), 'Call Grand Tichu?');
    });

    testWidgets('a second "New match" while the app runs shows the seats '
        'as they were at the last "Start match"', (tester) async {
      final starts = await pumpHome(tester);
      await tapNewMatch(tester);
      await chooseLevel(tester, 0, 3);
      await chooseLevel(tester, 0, 1);
      await startMatch(tester);
      await tester.tap(byKey('leave'));
      await tester.pumpAndSettle();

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

    testWidgets('a screen reader reads each row with its level and its '
        'seat, and it can choose the row', (tester) async {
      await pumpHome(tester);
      await tapNewMatch(tester);
      final handle = tester.ensureSemantics();
      for (final level in ['Random', 'Rules']) {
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
        title: 'New match: which bot in which seat?',
        names: ['Random', 'Rules'],
        plays: [
          'Plays any move that the rules allow.',
          'Plays by fixed rules of thumb.',
        ],
        seats: ['Left', 'Partner', 'Right'],
        information: 'All bots see only what a player in their seat sees.',
        back: 'Back',
        start: 'Start match',
      ),
      'de': (
        title: 'Neue Partie: welcher Bot an welchem Platz?',
        names: ['Zufall', 'Regeln'],
        plays: [
          'Spielt irgendeinen erlaubten Zug.',
          'Spielt nach festen Faustregeln.',
        ],
        seats: ['Links', 'Partner', 'Rechts'],
        information:
            'Alle Bots sehen nur, was ein Spieler an ihrem Platz sieht.',
        back: 'Zurück',
        start: 'Partie starten',
      ),
    };

    for (final MapEntry(key: locale, value: text) in texts.entries) {
      testWidgets('each card names its level and says how it plays, and '
          'one line says what all bots see ($locale)', (tester) async {
        await pumpHome(tester, locale: Locale(locale));
        await tapNewMatch(tester);
        expect(textOf(tester, 'level-title'), text.title);
        for (final level in [0, 1]) {
          expect(textOf(tester, 'level-$level-name'), text.names[level]);
          expect(textOf(tester, 'level-$level-plays'), text.plays[level]);
          // One line for all levels: no card repeats it.
          expect(byKey('level-$level-information'), findsNothing);
          final places = [3, 2, 1];
          for (var i = 0; i < places.length; i++) {
            expect(
              find.descendant(
                of: byKey('level-$level-seat-${places[i]}'),
                matching: find.text(text.seats[i]),
              ),
              findsOneWidget,
            );
          }
        }
        expect(textOf(tester, 'level-information'), text.information);
        expect(find.text(text.back), findsOneWidget);
        expect(find.text(text.start), findsOneWidget);
      });
    }

    test('the levels of the app are "Random" and "Rules", with the bots '
        'and the declared information of the bot specifications that a '
        'solo match seats for them', () {
      expect(appBotLevels, [randomBotLevel, rulesBotLevel]);
      expect(defaultBotLevel, rulesBotLevel);
      expect(botSeatPlaces, [3, 2, 1]);
      for (final level in appBotLevels) {
        // No search level in the list of the app before story 4.
        expect(level.botId, isNot(SearchBot.id));
        final session = LocalGameSession.solo(
          seed: 1,
          botIds: {2: level.botId},
          botPace: Duration.zero,
        );
        final spec = (session.view.holders[2] as BotHolder).spec;
        session.dispose();
        expect(spec.botId, level.botId);
        expect(spec.level, level.level);
        expect(spec.information, level.information);
        expect(createBot(spec).spec, spec);
      }
    });

    testWidgets('the screen has a row for each level of its list and a '
        'seat of a level that the list does not hold starts in the last '
        'card', (tester) async {
      final levels = [
        ...appBotLevels,
        BotLevel(level: 2, botId: SearchBot.id, plays: (_) => 'Thinks.'),
        BotLevel(level: 3, botId: SearchBot.id, plays: (_) => 'Thinks long.'),
      ];
      final starts = await pumpHome(tester, levels: levels.sublist(2));
      await tapNewMatch(tester);
      expect(byKey('level-0'), findsNothing);
      expect(textOf(tester, 'level-2-name'), 'Search');
      expect(textOf(tester, 'level-3-name'), 'Search, strong');
      expect(textOf(tester, 'level-3-plays'), 'Thinks long.');
      for (final place in [3, 2, 1]) {
        expect(chosenLevel(tester, place, levels: [2, 3]), 3);
      }
      await chooseLevel(tester, 2, 2);
      await startMatch(tester);
      expect(starts.bots.single, {3: levels[3], 2: levels[2], 1: levels[3]});
    });
  });
}
