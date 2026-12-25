import 'dart:async';
import 'dart:convert';

import 'package:flutter_test/flutter_test.dart';
import 'package:material_ui/material_ui.dart' hide Card;
import 'package:shared_preferences/shared_preferences.dart';
import 'package:tichu_app/app.dart';
import 'package:tichu_app/bot_levels.dart';
import 'package:tichu_app/l10n/app_localizations.dart';
import 'package:tichu_app/level_screen.dart';
import 'package:tichu_app/match/match_screen.dart';
import 'package:tichu_app/match/memory_helper.dart';
import 'package:tichu_app/match/texts.dart';
import 'package:tichu_app/saved_match.dart';
import 'package:tichu_app/solo.dart';
import 'package:tichu_app/storage.dart';
import 'package:tichu_bots/tichu_bots.dart';
import 'package:tichu_engine/tichu_engine.dart';
import 'package:tichu_table/tichu_table.dart';

import 'support.dart';

Finder byKey(String key) => find.byKey(Key(key));

/// A storage in memory that records each write and each delete.
class RecordingStorage implements AppStorage {
  RecordingStorage([Map<String, String> values = const {}])
    : _inner = MemoryStorage(values);

  final MemoryStorage _inner;

  /// `write <state version>` and `delete`, oldest first.
  final operations = <String>[];

  /// The stored text of the saved match, or null.
  String? get saved => _inner.values[savedSoloMatchKey];

  /// The saved match as the app reads it.
  TableSnapshot get snapshot => TableSnapshot.fromJson(jsonDecode(saved!));

  @override
  Future<String?> read(String key) => _inner.read(key);

  @override
  Future<void> write(String key, String value) {
    // The settings of a "Start match" are no saved match: stored, and not
    // recorded.
    if (key == settingsKey) return _inner.write(key, value);
    expect(key, savedSoloMatchKey);
    final json = jsonDecode(value) as Map<String, dynamic>;
    operations.add('write ${json['stateVersion']}');
    return _inner.write(key, value);
  }

  @override
  Future<void> delete(String key) {
    if (key == settingsKey) return _inner.delete(key);
    expect(key, savedSoloMatchKey);
    operations.add('delete');
    return _inner.delete(key);
  }
}

/// What a test sees of the sessions that the app starts.
class Sessions {
  /// Every session, oldest first: new and resumed ones.
  final all = <LocalGameSession>[];

  /// Every snapshot that a session handed to the app, oldest first.
  final snapshots = <TableSnapshot>[];

  /// What the app asked for at each new session.
  final newMatches = <NewMatch>[];

  /// The snapshots that "Continue" started from.
  final resumedFrom = <TableSnapshot>[];

  LocalGameSession get last => all.last;
}

/// Starts the app on [storage], with real local game sessions. A new match
/// has the seed [seed]. A new [key] makes a new app: the start after the
/// phone closed the app.
Future<Sessions> pumpApp(
  WidgetTester tester,
  AppStorage storage, {
  int seed = 26,
  Key? key,
  Locale locale = const Locale('en'),
  Sessions? sessions,
}) async {
  tester.view.physicalSize = phoneSize;
  tester.view.devicePixelRatio = 1;
  addTearDown(tester.view.reset);
  final seen = sessions ?? Sessions();
  await tester.pumpWidget(
    TichuApp(
      key: key,
      locale: locale,
      storage: storage,
      newSession: (match, onSnapshot) {
        seen.newMatches.add(match);
        final session = LocalGameSession.solo(
          seed: seed,
          onSnapshot: (snapshot) {
            seen.snapshots.add(snapshot);
            onSnapshot(snapshot);
          },
        );
        seen.all.add(session);
        return session;
      },
      resumeSession: (snapshot, onSnapshot) {
        seen.resumedFrom.add(snapshot);
        final session = LocalGameSession.resume(
          snapshot,
          onSnapshot: (snapshot) {
            seen.snapshots.add(snapshot);
            onSnapshot(snapshot);
          },
        );
        seen.all.add(session);
        return session;
      },
    ),
  );
  // The read of the saved match at the start, and the frame after it.
  await tester.pump();
  return seen;
}

/// The open trick on the screen: the cards of the play in front of each
/// seat that shows one, in the text form of the engine.
Map<int, List<String>> trickOnScreen(WidgetTester tester) => {
  for (var seat = 0; seat < seatCount; seat++) seat: ?playAtSeat(tester, seat),
};

/// What the table shows of the open trick of [view]: the last play of each
/// seat that has not passed since the top play.
Map<int, List<String>> trickOf(SeatView view) => {
  for (final play in view.trick)
    if (!view.passes.contains(play.seat))
      play.seat: [for (final card in play.combination.cards) '$card'],
};

/// The holders of a solo match with the seed [seed].
List<SeatHolder> holdersOf(int seed) => [
  const HumanHolder(''),
  for (var seat = 1; seat < seatCount; seat++)
    BotHolder(BotSpec(botId: RandomBot.id, seed: seed * 4 + seat)),
];

/// A saved match in round 3, one play before its end: the partner has
/// finished first, and the player leads with one card in the hand. The
/// play gives a double victory, 200 points, and the match ends at the
/// target of 300. With a higher [targetPoints] the play ends the round
/// only.
TableSnapshot lastPlaySnapshot({
  int targetPoints = 300,
  List<SeatHolder>? holders,
}) => TableSnapshot(
  stateVersion: 417,
  state: GameState(
    setup: MatchSetup(seed: 5, targetPoints: targetPoints),
    phase: Phase.playing,
    roundIndex: 2,
    totals: const [120, 80],
    hands: [
      parseCards('As'),
      parseCards('3j 4j'),
      const [],
      parseCards('5j 6j 7j'),
    ],
    grandTichuDecided: const [true, true, true, true],
    exchanges: [
      parseCards('2j 2s 2p'),
      parseCards('8j 8s 8p'),
      parseCards('9j 9s 9p'),
      parseCards('Tj Ts Tp'),
    ],
    turn: 0,
    finishOrder: const [2],
    won: [parseCards('Kj Ks'), const [], parseCards('Kp'), const []],
    // The finished tricks of the round: the won cards of the seats.
    tricks: [
      finishedTrick([trickPlay(0, 'Kj Ks')]),
      finishedTrick([trickPlay(2, 'Kp')]),
    ],
  ),
  holders: holders ?? holdersOf(5),
);

String textOfSnapshot(TableSnapshot snapshot) => jsonEncode(snapshot.toJson());

void main() {
  testWidgets('E01-REQ-37: the app saves the table snapshot of a solo match: '
      'the first one and one after each accepted move', (tester) async {
    final storage = RecordingStorage();
    final sessions = await pumpApp(tester, storage);
    // No saved match: the home screen is as it was before this story.
    expect(byKey('continue-match'), findsNothing);
    expect(byKey('save-unreadable'), findsNothing);
    expect(tester.widget(byKey('new-match')), isA<FilledButton>());
    expect(storage.saved, isNull);

    // No question with no saved match.
    await tester.tap(byKey('new-match'));
    await tester.pumpAndSettle();
    expect(find.byType(AlertDialog), findsNothing);
    await startMatch(tester);
    expect(find.byType(MatchScreen), findsOneWidget);
    final session = sessions.last;

    // The first snapshot and the 3 answers of the bots to "Grand Tichu?".
    expect(session.view.stateVersion, 3);
    expect(storage.operations, ['write 0', 'write 1', 'write 2', 'write 3']);
    expect(storage.snapshot, sessions.snapshots.last);
    expect(storage.snapshot.stateVersion, 3);
    expect(storage.snapshot.holders, holdersOf(26));
    expect(storage.snapshot.state.setup.seed, 26);

    // A move of the player: the storage holds the snapshot with the new
    // state version.
    await tester.tap(byKey('grand-tichu-no'));
    await tester.pump();
    expect(session.view.stateVersion, 4);
    expect(storage.snapshot.stateVersion, 4);
    expect(storage.snapshot, sessions.snapshots.last);
    expect(storage.snapshot.state.phase, Phase.exchange);
    expect(storage.snapshot.state.grandTichuDecided, [true, true, true, true]);

    // The exchange of the player and of the 3 bots.
    await tapHandCard(tester, '2s');
    await tapHandCard(tester, '3j');
    await tapHandCard(tester, '3p');
    await tester.tap(byKey('give-cards'));
    await tester.pump();
    expect(session.view.stateVersion, 8);
    expect(storage.snapshot.stateVersion, 8);
    expect(storage.snapshot.state.phase, Phase.playing);
    // The saved snapshot holds the full table: the hands of all 4 seats.
    expect(storage.snapshot.state.hands.map((hand) => hand.length), [
      14,
      14,
      14,
      14,
    ]);

    // A move of a bot is an accepted move too.
    await tester.pump(const Duration(seconds: 1));
    await tester.pump();
    expect(session.view.stateVersion, 9);
    expect(storage.snapshot.stateVersion, 9);
    expect(storage.snapshot, sessions.snapshots.last);
    expect(storage.snapshot.state.trick.single.seat, 1);

    // The saves reached the storage in the order of the snapshots: one
    // write for each state version, and no delete.
    expect(storage.operations, [for (var v = 0; v <= 9; v++) 'write $v']);
    expect(sessions.snapshots.map((snapshot) => snapshot.stateVersion), [
      for (var v = 0; v <= 9; v++) v,
    ]);
  });

  testWidgets('E01-REQ-38: after the phone closed the app in the middle of '
      'a trick, "Continue" shows the saved hand, trick, score and holders, '
      'and play goes on', (tester) async {
    final storage = RecordingStorage();
    var sessions = await pumpApp(tester, storage);
    await tester.tap(byKey('new-match'));
    await tester.pumpAndSettle();
    await startMatch(tester);
    await tester.tap(byKey('grand-tichu-no'));
    await tester.pump();
    await tapHandCard(tester, '2s');
    await tapHandCard(tester, '3j');
    await tapHandCard(tester, '3p');
    await tester.tap(byKey('give-cards'));
    await tester.pump();
    // The bots of the seats 1, 2 and 3 play: the player is at turn in the
    // middle of the trick.
    for (var i = 0; i < 3; i++) {
      await tester.pump(const Duration(seconds: 1));
      await tester.pump();
    }
    final before = sessions.last.view;
    expect(before.stateVersion, 11);
    expect(before.view.phase, Phase.playing);
    expect(before.view.trick, hasLength(3));
    expect(before.view.passes, isEmpty);
    expect(before.mustAct, isTrue);
    final hand = handCards(tester);
    final trick = trickOnScreen(tester);
    expect(hand, hasLength(14));
    expect(trick, trickOf(before.view));
    expect(trick.keys, [1, 2, 3]);
    final totals = textOf(tester, 'score-totals');
    final saved = storage.saved!;
    expect(storage.snapshot.stateVersion, 11);

    // The phone closes the app: nothing of it stays but the storage.
    await tester.pumpWidget(const SizedBox());
    expect(sessions.last.view.stateVersion, 11);
    expect(storage.saved, saved);

    // The next start: "Continue" is the main button, above "New match".
    sessions = await pumpApp(tester, storage, key: UniqueKey());
    expect(find.text('Continue'), findsOneWidget);
    expect(tester.widget(byKey('continue-match')), isA<FilledButton>());
    expect(tester.widget(byKey('new-match')), isA<OutlinedButton>());
    expect(
      tester.getCenter(byKey('continue-match')).dy,
      lessThan(tester.getCenter(byKey('new-match')).dy),
    );
    expect(byKey('save-unreadable'), findsNothing);

    await tester.tap(byKey('continue-match'));
    await tester.pumpAndSettle();
    expect(find.byType(MatchScreen), findsOneWidget);
    final session = sessions.last;
    expect(
      sessions.resumedFrom.single,
      TableSnapshot.fromJson(jsonDecode(saved)),
    );

    // The same table as before the stop, with the saved state version.
    final after = session.view;
    expect(after.stateVersion, 11);
    expect(after.view, before.view);
    expect(after.holders, before.holders);
    expect(after.legalMoves, before.legalMoves);
    expect(after.view.tricks, before.view.tricks);
    expect(handCards(tester), hand);
    expect(trickOnScreen(tester), trick);
    expect(textOf(tester, 'score-totals'), totals);
    expect(await targetText(tester), 'Target 1000');
    expect(isAtTurn(tester, 0), isTrue);
    expect(byKey('passed-seat-3'), findsNothing);
    for (final seat in [1, 2, 3]) {
      expect(
        labelOf(tester, 'seat-$seat-name'),
        startsWith(const ['Right', 'Partner', 'Left'][seat - 1]),
      );
      expect(
        labelOf(tester, 'seat-$seat-count'),
        '${before.view.cardCounts[seat]} cards',
      );
    }
    // The start of the session saved its first snapshot again: the same
    // text.
    expect(storage.saved, saved);

    // Play goes on: the player plays the Dragon, and the state version
    // counts on.
    await tapHandCard(tester, 'Dra');
    await tester.tap(byKey('play'));
    await tester.pump();
    expect(byKey('rejection'), findsNothing);
    expect(session.view.stateVersion, 12);
    expect(handCards(tester), hasLength(13));
    expect(storage.snapshot.stateVersion, 12);
    // The bots go on too, one in each second: the bot of seat 1 passes.
    await tester.pump(const Duration(seconds: 1));
    await tester.pump();
    expect(session.view.stateVersion, 13);
    expect(storage.snapshot.stateVersion, 13);
    expect(textOf(tester, 'passed-seat-1'), 'passes');
    expect(session.failure, isNull);

    // The phone closes the app again, now with a pass in the open trick:
    // "Continue" shows the pass of the saved trick too.
    final withPass = session.view;
    expect(withPass.view.passes, [1]);
    final trickWithPass = trickOnScreen(tester);
    await tester.pumpWidget(const SizedBox());
    sessions = await pumpApp(tester, storage, key: UniqueKey());
    await tester.tap(byKey('continue-match'));
    await tester.pump();
    await tester.pump(const Duration(milliseconds: 500));
    expect(sessions.last.view.stateVersion, 13);
    expect(sessions.last.view.view, withPass.view);
    expect(trickOnScreen(tester), trickWithPass);
    expect(textOf(tester, 'passed-seat-1'), 'passes');
  });

  testWidgets('E01-REQ-38: a match that stopped while a bot was at turn '
      'goes on with the move of the bot after one bot pace', (tester) async {
    final storage = RecordingStorage();
    var sessions = await pumpApp(tester, storage);
    await tester.tap(byKey('new-match'));
    await tester.pumpAndSettle();
    await startMatch(tester);
    await tester.tap(byKey('grand-tichu-no'));
    await tester.pump();
    await tapHandCard(tester, '2s');
    await tapHandCard(tester, '3j');
    await tapHandCard(tester, '3p');
    await tester.tap(byKey('give-cards'));
    await tester.pump();
    await tester.pump(const Duration(seconds: 1));
    await tester.pump();
    // The bot of seat 1 has led, and the bot of seat 2 is at turn.
    expect(sessions.last.view.stateVersion, 9);
    expect(sessions.last.view.view.turn, 2);
    final trick = trickOnScreen(tester);
    expect(trick, hasLength(1));
    await tester.pumpWidget(const SizedBox());

    sessions = await pumpApp(tester, storage, key: UniqueKey());
    await tester.tap(byKey('continue-match'));
    await tester.pump();
    final session = sessions.last;
    expect(session.view.stateVersion, 9);
    // The player sees the saved table for the bot pace: 1 s from the tap.
    await tester.pump(const Duration(milliseconds: 999));
    expect(session.view.stateVersion, 9);
    expect(trickOnScreen(tester), trick);
    expect(isAtTurn(tester, 2), isTrue);
    await tester.pump(const Duration(milliseconds: 1));
    await tester.pump();
    expect(session.view.stateVersion, 10);
    expect(trickOnScreen(tester), hasLength(2));
    expect(storage.snapshot.stateVersion, 10);
  });

  testWidgets('E01-REQ-38: the player leaves a match with no question and '
      'continues it from the home screen', (tester) async {
    final storage = RecordingStorage();
    final sessions = await pumpApp(tester, storage);
    await tester.tap(byKey('new-match'));
    await tester.pumpAndSettle();
    await startMatch(tester);
    await tester.tap(byKey('grand-tichu-no'));
    await tester.pump();
    final first = sessions.last;
    final hand = handCards(tester);
    expect(hand, hasLength(14));
    expect(first.view.stateVersion, 4);

    // "Leave" goes straight to the home screen, which now offers
    // "Continue".
    await leaveMatch(tester);
    expect(find.byType(AlertDialog), findsNothing);
    expect(find.byType(MatchScreen), findsNothing);
    expect(byKey('continue-match'), findsOneWidget);
    expect(byKey('new-match'), findsOneWidget);
    expect(() => first.send(const CallTichu()), throwsStateError);
    expect(storage.snapshot.stateVersion, 4);

    await tester.tap(byKey('continue-match'));
    await tester.pumpAndSettle();
    final second = sessions.last;
    expect(second, isNot(same(first)));
    expect(sessions.resumedFrom.single, sessions.snapshots[4]);
    expect(second.view.stateVersion, 4);
    expect(second.view.view, first.view.view);
    expect(handCards(tester), hand);
    expect(textOf(tester, 'prompt'), 'One card for each player');

    // The match goes on, and the back button of the phone leaves it the
    // same way.
    await tapHandCard(tester, '2s');
    await tapHandCard(tester, '3j');
    await tapHandCard(tester, '3p');
    await tester.tap(byKey('give-cards'));
    await tester.pump();
    expect(second.view.stateVersion, 8);
    await tester.binding.handlePopRoute();
    await tester.pumpAndSettle();
    expect(find.byType(AlertDialog), findsNothing);
    expect(find.byType(MatchScreen), findsNothing);
    expect(byKey('continue-match'), findsOneWidget);
    expect(storage.snapshot.stateVersion, 8);
    expect(
      storage.operations,
      [for (var v = 0; v <= 8; v++) 'write $v']..insert(5, 'write 4'),
    );
  });

  testWidgets('E01-REQ-38: "New match" asks before it replaces the saved '
      'match, and "No" keeps the saved match', (tester) async {
    final saved = textOfSnapshot(lastPlaySnapshot());
    final storage = RecordingStorage({savedSoloMatchKey: saved});
    final sessions = await pumpApp(tester, storage, seed: 26);
    expect(byKey('continue-match'), findsOneWidget);

    await tester.tap(byKey('new-match'));
    await tester.pumpAndSettle();
    expect(find.text('Start a new match?'), findsOneWidget);
    expect(find.text('The saved match is deleted.'), findsOneWidget);
    expect(find.text('Yes'), findsOneWidget);
    expect(find.text('No'), findsOneWidget);

    // "No": the saved match stays, and no match starts.
    await tester.tap(byKey('replace-cancel'));
    await tester.pumpAndSettle();
    expect(find.byType(AlertDialog), findsNothing);
    expect(find.byType(MatchScreen), findsNothing);
    expect(sessions.all, isEmpty);
    expect(storage.saved, saved);
    expect(storage.operations, isEmpty);
    expect(byKey('continue-match'), findsOneWidget);

    // A tap beside the question is a "No" too.
    await tester.tap(byKey('new-match'));
    await tester.pumpAndSettle();
    await tester.tapAt(const Offset(5, 5));
    await tester.pumpAndSettle();
    expect(find.byType(MatchScreen), findsNothing);
    expect(storage.saved, saved);

    // "Yes": a new match starts, and its first snapshots replace the saved
    // match.
    await tester.tap(byKey('new-match'));
    await tester.pumpAndSettle();
    await tester.tap(byKey('replace-confirm'));
    await tester.pumpAndSettle();
    // The question comes first, then the level screen (E02-REQ-07).
    expect(find.byType(MatchScreen), findsNothing);
    expect(storage.saved, saved);
    await startMatch(tester);
    expect(find.byType(MatchScreen), findsOneWidget);
    expect(sessions.resumedFrom, isEmpty);
    expect(sessions.last.view.stateVersion, 3);
    expect(sessions.last.view.view.roundIndex, 0);
    expect(storage.snapshot.stateVersion, 3);
    expect(storage.snapshot.state.setup, const MatchSetup(seed: 26));
    expect(storage.snapshot.holders, holdersOf(26));

    // Back on the home screen "Continue" is the new match.
    await leaveMatch(tester);
    await tester.tap(byKey('continue-match'));
    await tester.pumpAndSettle();
    expect(sessions.resumedFrom.single.state.setup, const MatchSetup(seed: 26));
    expect(handCards(tester), hasLength(8));
  });

  group('E01-REQ-39: a saved match that the app cannot read', () {
    final good = lastPlaySnapshot().toJson();
    final unreadable = <String, String>{
      'no JSON': 'Tichu {"schemaVersion":',
      'an empty text': '',
      'JSON that is no object': '[1, 2, 3]',
      'an unknown schema version of the table form': jsonEncode({
        ...good,
        'schemaVersion': 3,
      }),
      // AD-8: the match that the app saved before the finished tricks came
      // into the game state. No code migrates it.
      'version 1 of both forms, with a last '
          'move and no finished tricks': jsonEncode({
        'schemaVersion': 1,
        'stateVersion': good['stateVersion'],
        'state': {...good['state']! as Map<String, Object?>, 'schemaVersion': 1}
          ..remove('tricks'),
        'holders': good['holders'],
        'lastMove': {
          'seat': 2,
          'move': {
            'schemaVersion': 1,
            'type': 'playCards',
            'cards': [46],
            'phoenixAs': null,
            'wish': null,
          },
        },
      }),
      'the table form of version 2 around a game state of version 1':
          jsonEncode({
            ...good,
            'state': {
              ...good['state']! as Map<String, Object?>,
              'schemaVersion': 1,
            }..remove('tricks'),
          }),
      'the game state of the build before: version 2, with no finished rounds':
          jsonEncode({
            ...good,
            'state': {
              ...good['state']! as Map<String, Object?>,
              'schemaVersion': 2,
            }..remove('rounds'),
          }),
      'an unknown schema version of the game state': jsonEncode({
        ...good,
        'state': {
          ...good['state']! as Map<String, Object?>,
          'schemaVersion': 7,
        },
      }),
      'a missing field': jsonEncode({...good}..remove('holders')),
      'a card that does not exist': jsonEncode({
        ...good,
        'state': {
          ...good['state']! as Map<String, Object?>,
          'hands': [
            [99],
            <int>[],
            <int>[],
            <int>[],
          ],
        },
      }),
      'a match with no human seat': jsonEncode({
        ...good,
        'holders': [
          for (var seat = 0; seat < seatCount; seat++)
            const BotHolder(BotSpec(botId: RandomBot.id, seed: 1)).toJson(),
        ],
      }),
      // E02-REQ-09: `createBot` knows no such bot, so "Continue" could not
      // build the table.
      'a bot that the app does not know (E02-REQ-09)': jsonEncode({
        ...good,
        'holders': [
          const HumanHolder('').toJson(),
          const BotHolder(BotSpec(botId: RandomBot.id, seed: 1)).toJson(),
          const BotHolder(BotSpec(botId: 'later', level: 4, seed: 2)).toJson(),
          const BotHolder(BotSpec(botId: HeuristicBot.id, seed: 3)).toJson(),
        ],
      }),
      'a match that has ended': jsonEncode({
        ...good,
        'state': {
          ...good['state']! as Map<String, Object?>,
          'phase': 'matchEnd',
        },
      }),
    };

    unreadable.forEach((name, text) {
      testWidgets('$name: the app deletes it and tells the player', (
        tester,
      ) async {
        final storage = RecordingStorage({savedSoloMatchKey: text});
        final sessions = await pumpApp(tester, storage);

        expect(tester.takeException(), isNull);
        expect(
          textOf(tester, 'save-unreadable'),
          'The saved match could not be read and was deleted.',
        );
        expect(byKey('continue-match'), findsNothing);
        expect(storage.saved, isNull);
        expect(storage.operations, ['delete']);

        // "New match" starts a match with no question. Back on the home
        // screen the message is gone.
        await tester.tap(byKey('new-match'));
        await tester.pumpAndSettle();
        expect(find.byType(AlertDialog), findsNothing);
        await startMatch(tester);
        expect(find.byType(MatchScreen), findsOneWidget);
        expect(sessions.last.view.stateVersion, 3);
        await leaveMatch(tester);
        expect(byKey('save-unreadable'), findsNothing);
        expect(byKey('continue-match'), findsOneWidget);
      });
    });

    testWidgets('the message is in German on a German phone, and it does '
        'not come back at the next start', (tester) async {
      final storage = RecordingStorage({savedSoloMatchKey: '{}'});
      await pumpApp(tester, storage, locale: const Locale('de'));
      expect(
        textOf(tester, 'save-unreadable'),
        'Die gespeicherte Partie konnte nicht gelesen werden und wurde '
        'gelöscht.',
      );
      expect(find.text('Weiterspielen'), findsNothing);
      expect(find.text('Neue Partie'), findsOneWidget);

      await pumpApp(
        tester,
        storage,
        key: UniqueKey(),
        locale: const Locale('de'),
      );
      expect(byKey('save-unreadable'), findsNothing);
      expect(byKey('continue-match'), findsNothing);
      expect(storage.operations, ['delete']);
    });

    testWidgets('the message fits a small phone in both languages', (
      tester,
    ) async {
      await tester.runAsync(loadPhoneFont);
      for (final locale in ['en', 'de']) {
        final storage = RecordingStorage({savedSoloMatchKey: 'x'});
        await pumpApp(
          tester,
          storage,
          key: UniqueKey(),
          locale: Locale(locale),
        );
        tester.view.physicalSize = const Size(568, 320);
        await tester.pump();
        expect(byKey('save-unreadable'), findsOneWidget);
        expect(tester.takeException(), isNull);
        final screen = Offset.zero & const Size(568, 320);
        final message = tester.getRect(byKey('save-unreadable'));
        final button = tester.getRect(byKey('new-match'));
        expect(screen.contains(message.topLeft), isTrue, reason: locale);
        expect(screen.contains(message.bottomRight), isTrue, reason: locale);
        expect(screen.contains(button.bottomRight), isTrue, reason: locale);
      }
    });
  });

  for (final (locale, text, spoken) in [
    ('en', 'Round 4, 240 : −160', 'Round 4, Your team 240, opponents -160'),
    ('de', 'Runde 4, 240 : −160', 'Runde 4, Dein Team 240, Gegner -160'),
  ]) {
    testWidgets('E05-REQ-44: the home screen says where the saved match '
        'stands, the own team first ($locale)', (tester) async {
      final json = lastPlaySnapshot().toJson();
      final state = {
        ...json['state']! as Map<String, Object?>,
        'totals': [240, -160],
        'roundIndex': 3,
      };
      await pumpApp(
        tester,
        MemoryStorage({
          savedSoloMatchKey: jsonEncode({...json, 'state': state}),
        }),
        locale: Locale(locale),
      );
      final standing = tester.widget<Text>(byKey('saved-standing'));
      expect(standing.data, text);
      expect(standing.semanticsLabel, spoken);
    });
  }

  // The app knows one bot more than a match has bot seats: each bot sits
  // in one of the 2 matches at least.
  for (final first in [0, botLevels.length - 3]) {
    testWidgets('E02-REQ-09: a saved match with the bots that the app knows '
        'is readable, and "Continue" goes on with these bots (from bot '
        '$first of the ladder)', (tester) async {
      final holders = <SeatHolder>[
        const HumanHolder(''),
        for (final MapEntry(key: botId, value: level)
            in botLevels.entries.skip(first).take(3))
          BotHolder(BotSpec(botId: botId, level: level, seed: 7, playouts: 2)),
      ];
      expect(botLevels, hasLength(4));
      expect(holders, hasLength(seatCount));
      final saved = textOfSnapshot(lastPlaySnapshot(holders: holders));
      final storage = RecordingStorage({savedSoloMatchKey: saved});
      final sessions = await pumpApp(tester, storage);
      expect(tester.takeException(), isNull);
      expect(byKey('save-unreadable'), findsNothing);
      expect(storage.saved, saved);
      await tester.tap(byKey('continue-match'));
      await tester.pumpAndSettle();
      expect(find.byType(MatchScreen), findsOneWidget);
      expect(sessions.last.view.holders, holders);
      expect(tester.takeException(), isNull);
    });
  }

  testWidgets('E02-REQ-16, AD-8: "Continue" of a match that was saved with '
      'the bots of "Search", "Search, strong" and "Rules" goes on with the '
      'same levels and budgets', (tester) async {
    // The holders that a new solo match seats for the levels.
    final holders = <SeatHolder>[
      const HumanHolder(''),
      BotHolder(rulesBotLevel.spec(21)),
      BotHolder(searchStrongBotLevel.spec(22)),
      BotHolder(searchBotLevel.spec(23)),
    ];
    final saved = textOfSnapshot(lastPlaySnapshot(holders: holders));
    expect(saved, contains('"budgetMs":1000'));
    expect(saved, contains('"budgetMs":4000'));
    // The app as it starts on a phone, with its own game sessions.
    tester.view.physicalSize = phoneSize;
    tester.view.devicePixelRatio = 1;
    addTearDown(tester.view.reset);
    final storage = RecordingStorage({savedSoloMatchKey: saved});
    await tester.pumpWidget(
      TichuApp(storage: storage, locale: const Locale('en')),
    );
    await tester.pump();
    expect(byKey('save-unreadable'), findsNothing);
    await tester.tap(byKey('continue-match'));
    await tester.pumpAndSettle();
    expect(find.byType(MatchScreen), findsOneWidget);
    expect(tester.takeException(), isNull);
    // The session saves what it started from: the same holders.
    expect(storage.operations, ['write 417']);
    expect(storage.snapshot.holders, holders);
    final specs = [
      for (final holder in storage.snapshot.holders.whereType<BotHolder>())
        holder.spec,
    ];
    expect([for (final spec in specs) spec.level], [1, 3, 2]);
    expect(
      [for (final spec in specs) spec.budget],
      [null, const Duration(seconds: 4), const Duration(seconds: 1)],
    );

    // No bot has a move before the player. The last card of the player
    // ends the match, and the result names the levels.
    await tapHandCard(tester, 'As');
    await tester.tap(byKey('play'));
    await trickGoes(tester);
    expect(textOf(tester, 'winner'), 'Your team wins the match');
    expect(
      textOf(tester, 'bot-levels'),
      'Bots: Left Search (40 deals, 1\u00a0s) · '
      'Partner Search, strong (200 deals, 4\u00a0s) · Right Rules',
    );
    await tester.ensureVisible(byKey('bot-report'));
    await tester.tap(byKey('bot-report'));
    await tester.pumpAndSettle();
    expect(textOf(tester, 'report-level-3'), 'Search (40 deals, 1\u00a0s)');
    expect(
      textOf(tester, 'report-level-2'),
      'Search, strong (200 deals, 4\u00a0s)',
    );
    expect(textOf(tester, 'report-level-1'), 'Rules');
    // No bot has searched since "Continue": no row of the deals.
    expect(byKey('report-deals-3'), findsNothing);
    expect(
      textOf(tester, 'bot-report-resumed'),
      'Moves, times, faults and searches: counted since "Continue".',
    );
    await tester.tap(byKey('bot-report-close'));
    await tester.pumpAndSettle();
    await tester.tap(byKey('back-home'));
    await tester.pumpAndSettle();
    expect(storage.saved, isNull);
  });

  testWidgets('AD-8: a saved match of a build before the time budget, with '
      'no budget in its bot specifications, still reads and goes on', (
    tester,
  ) async {
    // The search bot as the builds before this story saved it: with a
    // playout count or with nothing, and never with a budget.
    final holders = <SeatHolder>[
      const HumanHolder(''),
      const BotHolder(BotSpec(botId: HeuristicBot.id, level: 1, seed: 21)),
      const BotHolder(BotSpec(botId: SearchBot.id, level: 2, seed: 22)),
      const BotHolder(
        BotSpec(botId: SearchBot.id, level: 2, seed: 23, playouts: 80),
      ),
    ];
    final saved = textOfSnapshot(lastPlaySnapshot(holders: holders));
    expect(saved, isNot(contains('budgetMs')));
    // The schema version of the snapshot is the one of those builds.
    expect(saved, contains('"schemaVersion":2'));
    final storage = RecordingStorage({savedSoloMatchKey: saved});
    final sessions = await pumpApp(tester, storage);
    expect(tester.takeException(), isNull);
    expect(byKey('save-unreadable'), findsNothing);
    expect(storage.saved, saved);
    await tester.tap(byKey('continue-match'));
    await tester.pumpAndSettle();
    expect(find.byType(MatchScreen), findsOneWidget);
    expect(sessions.last.view.holders, holders);
    for (final holder in sessions.last.view.holders.whereType<BotHolder>()) {
      expect(holder.spec.budget, isNull);
    }
    expect(tester.takeException(), isNull);
  });

  testWidgets('E02-REQ-07: "Back" on the level screen leads to the home '
      'screen with no new session, and the saved match is still there: '
      'also after "Yes" to the question', (tester) async {
    final saved = textOfSnapshot(lastPlaySnapshot());
    final storage = RecordingStorage({savedSoloMatchKey: saved});
    final sessions = await pumpApp(tester, storage);

    // The question of E01 comes first, then the level screen.
    await tester.tap(byKey('new-match'));
    await tester.pumpAndSettle();
    expect(find.byType(LevelScreen), findsNothing);
    expect(find.text('Start a new match?'), findsOneWidget);
    await tester.tap(byKey('replace-confirm'));
    await tester.pumpAndSettle();
    expect(find.byType(AlertDialog), findsNothing);
    expect(find.byType(LevelScreen), findsOneWidget);
    // Nothing is replaced yet.
    expect(sessions.all, isEmpty);
    expect(storage.saved, saved);
    expect(storage.operations, isEmpty);

    await tester.tap(byKey('level-back'));
    await tester.pumpAndSettle();
    expect(find.byType(LevelScreen), findsNothing);
    expect(find.byType(MatchScreen), findsNothing);
    expect(sessions.all, isEmpty);
    expect(storage.saved, saved);
    expect(storage.operations, isEmpty);
    expect(tester.widget(byKey('continue-match')), isA<FilledButton>());

    // The back button of the phone does the same.
    await tester.tap(byKey('new-match'));
    await tester.pumpAndSettle();
    await tester.tap(byKey('replace-confirm'));
    await tester.pumpAndSettle();
    await tester.binding.handlePopRoute();
    await tester.pumpAndSettle();
    expect(find.byType(LevelScreen), findsNothing);
    expect(sessions.all, isEmpty);
    expect(storage.saved, saved);

    // "Continue" still goes on with the saved match.
    await tester.tap(byKey('continue-match'));
    await tester.pumpAndSettle();
    expect(find.byType(MatchScreen), findsOneWidget);
    expect(sessions.resumedFrom.single, lastPlaySnapshot());
    expect(handCards(tester), ['As']);
    expect(storage.operations, ['write 417']);

    // The first snapshot of a new match is what replaces the saved match.
    await leaveMatch(tester);
    await tester.tap(byKey('new-match'));
    await tester.pumpAndSettle();
    await tester.tap(byKey('replace-confirm'));
    await tester.pumpAndSettle();
    expect(storage.snapshot.stateVersion, 417);
    await startMatch(tester);
    expect(storage.operations, [
      'write 417',
      'write 0',
      'write 1',
      'write 2',
      'write 3',
    ]);
    expect(storage.snapshot.state.setup, const MatchSetup(seed: 26));
  });

  testWidgets('E02-REQ-11, E02-REQ-19: a match that went on after '
      '"Continue" ends with the levels of its bots on the result, and its '
      'bot report counts from "Continue"', (tester) async {
    final holders = <SeatHolder>[
      const HumanHolder(''),
      const BotHolder(BotSpec(botId: HeuristicBot.id, level: 1, seed: 21)),
      const BotHolder(BotSpec(botId: RandomBot.id, seed: 22)),
      const BotHolder(BotSpec(botId: HeuristicBot.id, level: 1, seed: 23)),
    ];
    final storage = RecordingStorage({
      savedSoloMatchKey: textOfSnapshot(lastPlaySnapshot(holders: holders)),
    });
    final sessions = await pumpApp(tester, storage);
    await tester.tap(byKey('continue-match'));
    await tester.pumpAndSettle();
    expect(sessions.last.view.holders, holders);
    // While the match runs there is no button.
    expect(byKey('bot-report'), findsNothing);

    await tapHandCard(tester, 'As');
    await tester.tap(byKey('play'));
    await trickGoes(tester);
    expect(sessions.last.view.view.phase, Phase.matchEnd);
    expect(textOf(tester, 'winner'), 'Your team wins the match');
    expect(
      textOf(tester, 'bot-levels'),
      'Bots: Left Rules · Partner Random · Right Rules',
    );

    // The report of the local game session, read through the session.
    final report = sessions.last.botReport;
    expect(report.resumed, isTrue);
    await tester.ensureVisible(byKey('bot-report'));
    await tester.tap(byKey('bot-report'));
    await tester.pumpAndSettle();
    expect(textOf(tester, 'report-level-3'), 'Rules');
    expect(textOf(tester, 'report-level-2'), 'Random');
    expect(textOf(tester, 'report-level-1'), 'Rules');
    for (final seat in [1, 2, 3]) {
      expect(
        textOf(tester, 'report-longest-$seat'),
        thinkingTimeText(
          lookupAppLocalizations(const Locale('en')),
          report.seats[seat]!.longestThinkingTime,
        ),
      );
      expect(textOf(tester, 'report-faults-$seat'), '0');
    }
    expect(
      textOf(tester, 'bot-report-resumed'),
      'Moves, times, faults and searches: counted since "Continue".',
    );
    await tester.tap(byKey('bot-report-close'));
    await tester.pumpAndSettle();
    await tester.tap(byKey('back-home'));
    await tester.pumpAndSettle();
    expect(byKey('new-match'), findsOneWidget);
  });

  testWidgets('E01-REQ-40: when the match ends the app deletes the saved '
      'match, and the home screen offers no "Continue"', (tester) async {
    final storage = RecordingStorage({
      savedSoloMatchKey: textOfSnapshot(lastPlaySnapshot()),
    });
    var sessions = await pumpApp(tester, storage);
    await tester.tap(byKey('continue-match'));
    await tester.pumpAndSettle();
    final session = sessions.last;

    // The saved table: round 3, 120 to 80, the last card in the hand.
    expect(session.view.stateVersion, 417);
    expect(handCards(tester), ['As']);
    expect(textOf(tester, 'score-totals'), '120 : 80');
    expect(await targetText(tester), 'Target 300');
    expect(find.text('Round 3'), findsOneWidget);
    expect(textOf(tester, 'seat-2-place'), 'Place 1');
    expect(storage.operations, ['write 417']);
    // E01-REQ-42: the line after a trick comes from the finished tricks of
    // the saved game state, so it shows after a resume too.
    expect(textOf(tester, 'after-trick'), 'Partner: took the trick');
    expect(tricksButtonText(tester), 'Tricks');

    // The last play: a double victory, and the match is over.
    await tapHandCard(tester, 'As');
    await tester.tap(byKey('play'));
    await trickGoes(tester);
    expect(session.view.stateVersion, 418);
    expect(session.view.view.phase, Phase.matchEnd);
    expect(session.view.view.totals, [320, 80]);
    expect(sessions.snapshots.last.state.phase, Phase.matchEnd);
    expect(textOf(tester, 'winner'), 'Your team wins the match');
    // The storage holds no saved match.
    expect(storage.saved, isNull);
    expect(storage.operations, ['write 417', 'delete']);

    // Back on the home screen there is no "Continue".
    await tester.tap(byKey('back-home'));
    await tester.pumpAndSettle();
    expect(find.byType(MatchScreen), findsNothing);
    expect(byKey('continue-match'), findsNothing);
    expect(byKey('save-unreadable'), findsNothing);
    expect(tester.widget(byKey('new-match')), isA<FilledButton>());

    // Nor at the next start of the app. "New match" asks no question.
    sessions = await pumpApp(tester, storage, key: UniqueKey());
    expect(byKey('continue-match'), findsNothing);
    await tester.tap(byKey('new-match'));
    await tester.pumpAndSettle();
    expect(find.byType(AlertDialog), findsNothing);
    await startMatch(tester);
    expect(find.byType(MatchScreen), findsOneWidget);
    expect(sessions.last.view.stateVersion, 3);
  });

  testWidgets('E05-REQ-43: "Play again" after a match that went on after '
      '"Continue" starts a match that the app saves', (tester) async {
    final storage = RecordingStorage({
      savedSoloMatchKey: textOfSnapshot(lastPlaySnapshot()),
    });
    final sessions = await pumpApp(tester, storage);
    await tester.tap(byKey('continue-match'));
    await tester.pumpAndSettle();
    await tapHandCard(tester, 'As');
    await tester.tap(byKey('play'));
    await trickGoes(tester);
    expect(storage.saved, isNull);

    await tester.tap(byKey('play-again'));
    await tester.pumpAndSettle();
    expect(sessions.all, hasLength(2));
    expect(find.byType(MatchScreen), findsOneWidget);
    expect(sessions.newMatches.single.targetPoints, 300);
    final old = holdersOf(5);
    for (final seat in [1, 2, 3]) {
      final spec = (old[seat] as BotHolder).spec;
      expect(sessions.newMatches.single.bots[seat]!.spec(spec.seed), spec);
    }
    // The storage holds the new match, and the home screen offers it.
    expect(storage.snapshot, sessions.snapshots.last);
    expect(storage.snapshot.state.rounds, isEmpty);
    await leaveMatch(tester);
    expect(byKey('continue-match'), findsOneWidget);
  });

  testWidgets('E01-REQ-34, E01-REQ-43: a match that resumes at the end of '
      'a round shows the result, and the memory helper has the tricks of the '
      'round', (tester) async {
    // The round ends with the last card of the player, and the match goes
    // on. The app saved this snapshot, and the phone closed the app.
    final before = lastPlaySnapshot(targetPoints: 1000);
    final played = apply(before.state, 0, PlayCards(parseCards('As')));
    final end = TableSnapshot(
      stateVersion: 418,
      state: (played as Accepted).state,
      holders: before.holders,
    );
    expect(end.state.phase, Phase.roundEnd);
    expect(end.state.tricks, hasLength(3));
    final storage = RecordingStorage({savedSoloMatchKey: textOfSnapshot(end)});
    final sessions = await pumpApp(tester, storage);
    await tester.tap(byKey('continue-match'));
    await tester.pumpAndSettle();
    final session = sessions.last;
    expect(session.view.view.phase, Phase.roundEnd);
    expect(sessions.resumedFrom.single, end);

    expect(byKey('result'), findsOneWidget);

    // The memory helper: the 3 tricks of the round, and their cards
    // marked as played.
    expect(tricksButtonText(tester), 'Tricks');
    await tester.tap(byKey('tricks-button'));
    await tester.pumpAndSettle();
    expect(textOf(tester, 'look-taken'), 'You: took the trick, 0 points');
    for (final number in [3, 2, 1]) {
      expect(find.text('Trick $number'), findsOneWidget);
      if (number > 1) await tester.tap(byKey('look-back'));
      await tester.pump();
    }
    expect(byKey('look-back'), findsNothing);
    for (final card in ['Kj', 'Ks', 'Kp', 'As']) {
      expect(overviewStatus(tester, card), OverviewStatus.played);
    }
    expect(overviewStatus(tester, 'Ap'), OverviewStatus.plain);
    await tester.tap(byKey('tricks-close'));
    await tester.pumpAndSettle();
    expect(byKey('tricks-panel'), findsNothing);

    // The next round starts with no finished trick.
    await tester.tap(byKey('next-round'));
    await tester.pumpAndSettle();
    expect(session.view.view.roundIndex, 3);
    expect(session.view.view.tricks, isEmpty);
    expect(tricksButtonText(tester), 'Tricks');
    expect(session.failure, isNull);
  });

  testWidgets('the app as it starts on a phone reads and writes the saved '
      'match with shared_preferences', (tester) async {
    tester.view.physicalSize = phoneSize;
    tester.view.devicePixelRatio = 1;
    addTearDown(tester.view.reset);

    // A stored value that is no saved match: deleted, with the message.
    SharedPreferences.setMockInitialValues({savedSoloMatchKey: 'garbage'});
    await tester.pumpWidget(
      TichuApp(key: UniqueKey(), locale: const Locale('en')),
    );
    await tester.pumpAndSettle();
    expect(byKey('save-unreadable'), findsOneWidget);
    expect(byKey('continue-match'), findsNothing);
    var preferences = await SharedPreferences.getInstance();
    expect(preferences.containsKey(savedSoloMatchKey), isFalse);

    // A new match is saved under its key, beside the settings of its start.
    await tester.tap(byKey('new-match'));
    await tester.pumpAndSettle();
    await startMatch(tester);
    final saved = preferences.getString(savedSoloMatchKey);
    expect(saved, isNotNull);
    expect(TableSnapshot.fromJson(jsonDecode(saved!)).stateVersion, 3);
    expect(preferences.getKeys(), {savedSoloMatchKey, settingsKey});
    await tester.pumpWidget(const SizedBox());

    // The next start offers "Continue" for it.
    SharedPreferences.setMockInitialValues({savedSoloMatchKey: saved});
    await tester.pumpWidget(
      TichuApp(key: UniqueKey(), locale: const Locale('en')),
    );
    await tester.pumpAndSettle();
    expect(byKey('continue-match'), findsOneWidget);
    await tester.tap(byKey('continue-match'));
    await tester.pumpAndSettle();
    expect(find.byType(MatchScreen), findsOneWidget);
    expect(handCards(tester), hasLength(8));
    preferences = await SharedPreferences.getInstance();
    expect(preferences.getString(savedSoloMatchKey), saved);
  });

  group('the store of the saved match', () {
    test('an older snapshot never replaces a newer one: the writes go to '
        'the storage one after the other', () async {
      final storage = SlowStorage();
      final store = SavedMatchStore(storage);
      await store.ready;
      expect(store.loaded, isTrue);
      expect(store.snapshot, isNull);

      final first = lastPlaySnapshot();
      TableSnapshot version(int stateVersion) => TableSnapshot(
        stateVersion: stateVersion,
        state: first.state,
        holders: first.holders,
      );
      // The first write is slow, the next ones are fast.
      store
        ..save(version(1))
        ..save(version(2))
        ..save(version(3));
      expect(store.snapshot, version(3));
      await Future<void>.delayed(Duration.zero);
      expect(storage.started, ['write 1']);
      expect(storage.finished, isEmpty);
      storage.release();
      await store.written;
      expect(storage.started, ['write 1', 'write 2', 'write 3']);
      expect(storage.finished, ['write 1', 'write 2', 'write 3']);
      expect(
        TableSnapshot.fromJson(jsonDecode(storage.value!)).stateVersion,
        3,
      );

      // The end of the match deletes the saved match, after the writes
      // before it.
      store
        ..save(version(4))
        ..save(
          TableSnapshot(
            stateVersion: 5,
            state: first.state.copyWith(phase: Phase.matchEnd),
            holders: first.holders,
          ),
        );
      expect(store.snapshot, isNull);
      await store.written;
      expect(storage.finished.sublist(3), ['write 4', 'delete']);
      expect(storage.value, isNull);
    });

    test('the store tells its listeners when a saved match appears or goes, '
        'not at each move', () async {
      final store = SavedMatchStore(MemoryStorage());
      var calls = 0;
      store.addListener(() => calls++);
      await store.ready;
      expect(calls, 1);
      final first = lastPlaySnapshot();
      store.save(first);
      expect(calls, 2);
      store.save(
        TableSnapshot(
          stateVersion: 418,
          state: first.state,
          holders: first.holders,
        ),
      );
      expect(calls, 2);
      store.save(
        TableSnapshot(
          stateVersion: 419,
          state: first.state.copyWith(phase: Phase.matchEnd),
          holders: first.holders,
        ),
      );
      expect(calls, 3);
      await store.written;
      store.dispose();
    });

    test('only the newest session saves: a snapshot of a session before it '
        'changes nothing', () async {
      final storage = MemoryStorage();
      final store = SavedMatchStore(storage);
      await store.ready;
      final first = lastPlaySnapshot();
      TableSnapshot at(int version, {Phase? phase}) => TableSnapshot(
        stateVersion: version,
        state: phase == null ? first.state : first.state.copyWith(phase: phase),
        holders: first.holders,
      );
      // The player leaves a match and continues it at once: for a moment
      // the session of the left screen still runs.
      final old = store.sink();
      old(at(10));
      final current = store.sink();
      current(at(11));
      old(at(12));
      expect(store.snapshot, at(11));
      old(at(13, phase: Phase.matchEnd));
      expect(store.snapshot, at(11));
      current(at(14));
      await store.written;
      expect(store.snapshot, at(14));
      expect(storage.values[savedSoloMatchKey], textOfSnapshot(at(14)));
      store.dispose();
    });

    test('a save before the end of the read at the start wins', () async {
      final storage = MemoryStorage({savedSoloMatchKey: 'garbage'});
      final store = SavedMatchStore(storage);
      final snapshot = lastPlaySnapshot();
      store.save(snapshot);
      await store.ready;
      await store.written;
      expect(store.unreadable, isFalse);
      expect(store.snapshot, snapshot);
      expect(storage.values[savedSoloMatchKey], textOfSnapshot(snapshot));
    });

    test('a failure of the storage is reported, and the next save still '
        'reaches the storage', () async {
      final reported = <FlutterErrorDetails>[];
      final previous = FlutterError.onError;
      FlutterError.onError = reported.add;
      addTearDown(() => FlutterError.onError = previous);

      final storage = FailingStorage();
      final log = <String>[];
      final store = SavedMatchStore(storage, log: log.add);
      // The read fails: the app goes on with no saved match.
      await store.ready;
      expect(store.loaded, isTrue);
      expect(store.snapshot, isNull);
      expect(store.unreadable, isFalse);
      expect(reported, hasLength(1));

      final snapshot = lastPlaySnapshot();
      store.save(snapshot);
      await store.written;
      expect(reported, hasLength(2));
      expect(reported.last.exception, isStateError);
      expect(log, hasLength(2));
      expect(log.last, startsWith('saved match: the storage failed'));
      // The match is still the saved match of this run of the app.
      expect(store.snapshot, snapshot);

      storage.failing = false;
      store.save(snapshot);
      await store.written;
      expect(reported, hasLength(2));
      expect(storage.values[savedSoloMatchKey], textOfSnapshot(snapshot));
    });
  });

  group('the storage on shared_preferences', () {
    test('reads, writes and deletes one text for each key', () async {
      SharedPreferences.setMockInitialValues({});
      const storage = SharedPreferencesStorage();
      expect(await storage.read(savedSoloMatchKey), isNull);
      await storage.write(savedSoloMatchKey, 'first');
      await storage.write(savedSoloMatchKey, 'second');
      await storage.write('other', 'value');
      expect(await storage.read(savedSoloMatchKey), 'second');
      final preferences = await SharedPreferences.getInstance();
      expect(preferences.getString(savedSoloMatchKey), 'second');
      await storage.delete(savedSoloMatchKey);
      expect(await storage.read(savedSoloMatchKey), isNull);
      expect(await storage.read('other'), 'value');
      // A delete with nothing stored does nothing.
      await storage.delete(savedSoloMatchKey);
      expect(savedSoloMatchKey, 'solo_match');
    });

    test('a stored value of another type comes back as its text', () async {
      SharedPreferences.setMockInitialValues({savedSoloMatchKey: 42});
      const storage = SharedPreferencesStorage();
      expect(await storage.read(savedSoloMatchKey), '42');
    });

    test('the fake in memory behaves the same way', () async {
      final storage = MemoryStorage({'a': '1'});
      expect(await storage.read('a'), '1');
      expect(await storage.read('b'), isNull);
      await storage.write('b', '2');
      await storage.write('a', '3');
      expect(storage.values, {'a': '3', 'b': '2'});
      await storage.delete('a');
      await storage.delete('a');
      expect(storage.values, {'b': '2'});
    });
  });
}

/// A storage whose first write waits until [release].
class SlowStorage implements AppStorage {
  final started = <String>[];
  final finished = <String>[];
  final _gate = Completer<void>();
  String? value;

  void release() => _gate.complete();

  @override
  Future<String?> read(String key) async => value;

  @override
  Future<void> write(String key, String value) async {
    final json = jsonDecode(value) as Map<String, dynamic>;
    final name = 'write ${json['stateVersion']}';
    started.add(name);
    if (started.length == 1) await _gate.future;
    this.value = value;
    finished.add(name);
  }

  @override
  Future<void> delete(String key) async {
    started.add('delete');
    value = null;
    finished.add('delete');
  }
}

/// A storage that throws while [failing] is true.
class FailingStorage implements AppStorage {
  final _inner = MemoryStorage();
  bool failing = true;

  Map<String, String> get values => _inner.values;

  @override
  Future<String?> read(String key) async {
    if (failing) throw StateError('no storage');
    return _inner.read(key);
  }

  @override
  Future<void> write(String key, String value) async {
    if (failing) throw StateError('no storage');
    return _inner.write(key, value);
  }

  @override
  Future<void> delete(String key) => _inner.delete(key);
}
