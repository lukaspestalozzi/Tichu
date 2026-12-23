import 'dart:convert';

import 'package:test/test.dart';
import 'package:tichu_engine/tichu_engine.dart';

import 'helpers.dart';

/// [json] as it comes back from JSON text: what a decoder gets from the
/// storage or from the link.
Object? throughText(Object? json) => jsonDecode(jsonEncode(json));

/// A game state and the accepted moves of a random match, with their seats.
final class RandomMatch {
  final states = <GameState>[];
  final moves = <(int, Move)>[];
}

/// Plays a match with random listed moves to its end. A seat that need not
/// act makes one of its optional moves (a Tichu call, a bomb) now and then.
RandomMatch playRandomMatch(int seed, {int targetPoints = 300}) {
  final rng = Rng(seed + 4711);
  final match = RandomMatch();
  var state = newGame(MatchSetup(seed: seed, targetPoints: targetPoints));
  match.states.add(state);
  while (state.phase != Phase.matchEnd) {
    final actors = seatsToAct(state);
    var seat = actors[rng.nextInt(actors.length)];
    if (rng.nextInt(4) == 0) {
      final others = [
        for (var s = 0; s < seatCount; s++)
          if (!actors.contains(s) && legalMoves(state, s).isNotEmpty) s,
      ];
      if (others.isNotEmpty) seat = others[rng.nextInt(others.length)];
    }
    var legal = legalMoves(state, seat);
    // Few calls: a failed call costs points, and a match of many failed
    // calls does not end.
    if (rng.nextInt(16) != 0) {
      final quiet = [
        for (final move in legal)
          if (move is! CallTichu && move != const GrandTichuDecision(true))
            move,
      ];
      if (quiet.isNotEmpty) legal = quiet;
    }
    final move = legal[rng.nextInt(legal.length)];
    state = accept(state, seat, move);
    match.states.add(state);
    match.moves.add((seat, move));
    expect(match.states.length, lessThan(20000), reason: 'seed $seed');
  }
  return match;
}

/// Every place in the JSON value [json], as the list of keys and indexes
/// that leads to it. The value itself has the empty path.
Iterable<List<Object>> pathsOf(Object? json) sync* {
  yield const [];
  if (json is Map<String, Object?>) {
    for (final entry in json.entries) {
      for (final path in pathsOf(entry.value)) {
        yield [entry.key, ...path];
      }
    }
  } else if (json is List<Object?>) {
    for (var i = 0; i < json.length; i++) {
      for (final path in pathsOf(json[i])) {
        yield [i, ...path];
      }
    }
  }
}

/// A deep copy of [json] with [value] at [path]. With [remove] the place
/// is taken out of its map or list instead.
Object? replaced(
  Object? json,
  List<Object> path,
  Object? value, {
  bool remove = false,
}) {
  if (path.isEmpty) return value;
  final rest = path.sublist(1);
  final last = rest.isEmpty && remove;
  if (json is Map<String, Object?>) {
    return {
      for (final entry in json.entries)
        if (entry.key != path.first)
          entry.key: entry.value
        else if (!last)
          entry.key: replaced(entry.value, rest, value, remove: remove),
    };
  }
  final list = json! as List<Object?>;
  return [
    for (var i = 0; i < list.length; i++)
      if (i != path.first)
        list[i]
      else if (!last)
        replaced(list[i], rest, value, remove: remove),
  ];
}

/// Values that are wrong at most places of a JSON form.
const List<Object?> junk = [
  null,
  true,
  'x',
  -1,
  99,
  1.5,
  <Object?>[],
  <String, Object?>{},
  [1, 2, 3],
  {'seat': 0},
];

/// Decodes [json] after each single change: one place removed, or one
/// place replaced by a junk value. A decoder may accept a changed value;
/// when it does not, it must throw a [FormatException] and nothing else.
/// Returns the number of rejected values.
int sweep(Object? json, Object? Function(Object? json) decode) {
  var rejected = 0;
  void attempt(Object? changed) {
    try {
      decode(throughText(changed));
    } on FormatException {
      rejected++;
    }
  }

  for (final path in pathsOf(json)) {
    if (path.isNotEmpty) attempt(replaced(json, path, null, remove: true));
    for (final value in junk) {
      attempt(replaced(json, path, value));
    }
  }
  return rejected;
}

Matcher get throwsFormat => throwsA(isA<FormatException>());

void main() {
  group('AD-8 JSON form of a move', () {
    final moves = <Move>[
      const GrandTichuDecision(true),
      const GrandTichuDecision(false),
      const CallTichu(),
      ExchangeCards(cs('2j Ks Dra')),
      play('Mah'),
      play('Mah', wish: 14),
      play('5j 5s 9p 9r Phx', phoenixAs: 5),
      play('5j 6s 7p 8r Phx', phoenixAs: 4),
      play('2j 2s 2p 2r'),
      const Pass(),
      for (var seat = 0; seat < seatCount; seat++) GiveDragonTrick(seat),
      const StartNextRound(),
    ];

    test('each move type comes back equal from its JSON text', () {
      final types = <Type>{};
      for (final move in moves) {
        final decoded = Move.fromJson(throughText(move.toJson()));
        expect(decoded, move);
        expect(decoded.runtimeType, move.runtimeType);
        expect(decoded.hashCode, move.hashCode);
        types.add(move.runtimeType);
      }
      expect(types, hasLength(7));
    });

    test('the form is plain: a type name, card ids, the schema version', () {
      expect(const Pass().toJson(), {'schemaVersion': 3, 'type': 'pass'});
      expect(const CallTichu().toJson()['type'], 'callTichu');
      expect(const StartNextRound().toJson()['type'], 'startNextRound');
      expect(const GrandTichuDecision(true).toJson(), {
        'schemaVersion': 3,
        'type': 'grandTichuDecision',
        'call': true,
      });
      expect(const GiveDragonTrick(3).toJson(), {
        'schemaVersion': 3,
        'type': 'giveDragonTrick',
        'toSeat': 3,
      });
      expect(ExchangeCards(cs('2j Ks Dra')).toJson(), {
        'schemaVersion': 3,
        'type': 'exchangeCards',
        'cards': [0, 45, 55],
      });
      expect(play('Mah 2j 3j 4j 5j', wish: 9).toJson(), {
        'schemaVersion': 3,
        'type': 'playCards',
        'cards': [0, 4, 8, 12, 52],
        'phoenixAs': null,
        'wish': 9,
      });
      expect(engineSchemaVersion, 3);
    });

    test('an unknown schema version is a FormatException', () {
      for (final move in moves) {
        // 2 is the schema version before: no decoder reads it.
        for (final version in [0, 1, 2, 4, '3', null, 3.5, 3.0]) {
          final json = {...move.toJson(), 'schemaVersion': version};
          expect(() => Move.fromJson(throughText(json)), throwsFormat);
        }
        final json = {...move.toJson()}..remove('schemaVersion');
        expect(() => Move.fromJson(throughText(json)), throwsFormat);
      }
    });

    test('malformed input is a FormatException', () {
      Map<String, Object?> json(String type, [Map<String, Object?>? fields]) =>
          {'schemaVersion': 3, 'type': type, ...?fields};
      final bad = <Object?>[
        null,
        'pass',
        7,
        <Object?>[],
        <String, Object?>{},
        {'schemaVersion': 3},
        json('fold'),
        {'schemaVersion': 3, 'type': 7},
        json('grandTichuDecision'),
        json('grandTichuDecision', {'call': 'yes'}),
        json('grandTichuDecision', {'call': 1}),
        json('exchangeCards'),
        json('exchangeCards', {'cards': '0 1 2'}),
        json('exchangeCards', {
          'cards': [0, 1, 56],
        }),
        json('exchangeCards', {
          'cards': [0, 1, -1],
        }),
        json('exchangeCards', {
          'cards': [0, 1, '2'],
        }),
        json('exchangeCards', {
          'cards': [0, 1, 2.0],
        }),
        json('playCards', {
          'cards': [0],
        }),
        json('playCards', {
          'cards': [0],
          'phoenixAs': null,
        }),
        json('playCards', {
          'cards': [0],
          'phoenixAs': null,
          'wish': 15,
        }),
        json('playCards', {
          'cards': [0],
          'phoenixAs': null,
          'wish': 1,
        }),
        json('playCards', {
          'cards': [0],
          'phoenixAs': 1,
          'wish': null,
        }),
        json('playCards', {
          'cards': [0],
          'phoenixAs': '5',
          'wish': null,
        }),
        json('playCards', {
          'cards': [99],
          'phoenixAs': null,
          'wish': null,
        }),
        json('giveDragonTrick'),
        json('giveDragonTrick', {'toSeat': 4}),
        json('giveDragonTrick', {'toSeat': -1}),
        json('giveDragonTrick', {'toSeat': '1'}),
      ];
      for (final value in bad) {
        expect(
          () => Move.fromJson(throughText(value)),
          throwsFormat,
          reason: '$value',
        );
      }
    });

    test('a decoder throws nothing but a FormatException', () {
      var rejected = 0;
      for (final move in moves) {
        rejected += sweep(move.toJson(), Move.fromJson);
      }
      expect(rejected, greaterThan(100));
    });
  });

  group('AD-8 JSON form of a match setup', () {
    test('a match setup comes back equal from its JSON text', () {
      for (final setup in const [
        MatchSetup(seed: 0),
        MatchSetup(seed: 7, targetPoints: 500),
        MatchSetup(seed: 1766400000000),
        MatchSetup(seed: -3, targetPoints: 1),
      ]) {
        expect(MatchSetup.fromJson(throughText(setup.toJson())), setup);
      }
      expect(const MatchSetup(seed: 7).toJson(), {
        'schemaVersion': 3,
        'seed': 7,
        'targetPoints': 1000,
      });
    });

    test('an unknown schema version and malformed input are a '
        'FormatException', () {
      final bad = <Object?>[
        null,
        'x',
        <Object?>[],
        <String, Object?>{},
        {'seed': 7, 'targetPoints': 1000},
        {'schemaVersion': 4, 'seed': 7, 'targetPoints': 1000},
        // The schema version before.
        {'schemaVersion': 2, 'seed': 7, 'targetPoints': 1000},
        {'schemaVersion': 0, 'seed': 7, 'targetPoints': 1000},
        {'schemaVersion': '3', 'seed': 7, 'targetPoints': 1000},
        {'schemaVersion': 3, 'targetPoints': 1000},
        {'schemaVersion': 3, 'seed': 7},
        {'schemaVersion': 3, 'seed': '7', 'targetPoints': 1000},
        {'schemaVersion': 3, 'seed': 7.5, 'targetPoints': 1000},
        {'schemaVersion': 3, 'seed': 7, 'targetPoints': null},
      ];
      for (final value in bad) {
        expect(
          () => MatchSetup.fromJson(throughText(value)),
          throwsFormat,
          reason: '$value',
        );
      }
      sweep(const MatchSetup(seed: 7).toJson(), MatchSetup.fromJson);
    });
  });

  group('AD-8 JSON form of a finished round', () {
    const round = FinishedRound(
      score: [160, -60],
      calls: [
        TichuCall.tichu,
        TichuCall.grandTichu,
        TichuCall.none,
        TichuCall.none,
      ],
      first: 0,
    );

    test('E05-REQ-41: the totals are the sum of the finished rounds in every '
        'state of a match', () {
      var most = 0;
      for (var seed = 0; seed < 5; seed++) {
        for (final state in playRandomMatch(seed).states) {
          final ended =
              state.phase == Phase.roundEnd || state.phase == Phase.matchEnd;
          expect(state.rounds, hasLength(state.roundIndex + (ended ? 1 : 0)));
          for (final team in [0, 1]) {
            expect(
              state.rounds.fold(0, (sum, round) => sum + round.score[team]),
              state.totals[team],
            );
          }
          if (ended) {
            expect(state.rounds.last.score, state.result!.score);
            expect(state.rounds.last.calls, state.calls);
            expect(state.rounds.last.first, state.finishOrder.first);
          }
          if (state.rounds.length > most) most = state.rounds.length;
        }
      }
      expect(most, greaterThan(1));
    });

    test('it comes back equal, and bad input is a FormatException', () {
      final json = round.toJson();
      expect(json, {
        'score': [160, -60],
        'calls': ['tichu', 'grandTichu', 'none', 'none'],
        'first': 0,
      });
      expect(FinishedRound.fromJson(throughText(json)), round);
      for (final change in <String, Object?>{
        'score': [160],
        'calls': ['tichu'],
        'first': -1,
      }.entries) {
        expect(
          () => FinishedRound.fromJson(
            throughText({...json, change.key: change.value}),
          ),
          throwsFormat,
        );
      }
      expect(sweep(json, FinishedRound.fromJson), greaterThan(5));
    });
  });

  group('AD-8 JSON form of a card, a trick play and a round result', () {
    test('a card is its id', () {
      for (final card in fullDeck()) {
        expect(card.toJson(), card.id);
        expect(Card.fromJson(throughText(card.toJson())), card);
      }
      for (final bad in <Object?>[-1, 56, '5', 5.0, null, true]) {
        expect(() => Card.fromJson(bad), throwsFormat, reason: '$bad');
      }
    });

    test('a round result comes back equal', () {
      const result = RoundResult(
        cardPoints: [200, 0],
        callPoints: [-100, 200],
        doubleVictory: true,
      );
      expect(RoundResult.fromJson(throughText(result.toJson())), result);
      for (final bad in <Object?>[
        null,
        {
          'cardPoints': [1],
          'callPoints': [0, 0],
          'doubleVictory': false,
        },
        {
          'cardPoints': [1, 2],
          'callPoints': [0, 0, 0],
          'doubleVictory': false,
        },
        {
          'cardPoints': [1, 2],
          'callPoints': [0, 0],
          'doubleVictory': 0,
        },
        {
          'cardPoints': [1, 2],
          'callPoints': [0, 0],
        },
      ]) {
        expect(() => RoundResult.fromJson(bad), throwsFormat, reason: '$bad');
      }
    });

    test('a trick play stores its cards and the rank of the Phoenix, and '
        'classify names the combination again', () {
      final plays = [
        TrickPlay(0, combo('Kj')),
        TrickPlay(1, combo('Dog')),
        TrickPlay(2, combo('Phx')),
        TrickPlay(3, combo('7j Phx')),
        TrickPlay(0, combo('5j 5s 9p 9r Phx')),
        TrickPlay(1, combo('5j 5s 9p 9r Phx', phoenixAs: 5)),
        TrickPlay(2, combo('5j 6s 7p 8r Phx')),
        TrickPlay(3, combo('5j 6s 7p 8r Phx', phoenixAs: 4)),
        TrickPlay(0, combo('Mah 2j 3s 4p 5r 6j')),
        TrickPlay(1, combo('Tj Ts Jp Phx')),
        TrickPlay(2, combo('2j 2s 2p 2r')),
        TrickPlay(3, combo('9j Tj Jj Qj Kj')),
      ];
      for (final trickPlay in plays) {
        final json = trickPlay.toJson();
        expect(json.keys, ['seat', 'cards', 'phoenixRank']);
        final decoded = TrickPlay.fromJson(throughText(json));
        expect(decoded, trickPlay);
        expect(decoded.combination.type, trickPlay.combination.type);
        expect(decoded.combination.rank2, trickPlay.combination.rank2);
        expect(decoded.combination.phoenixAs, trickPlay.combination.phoenixAs);
      }
      expect(TrickPlay(1, combo('5j 5s 9p 9r Phx', phoenixAs: 5)).toJson(), {
        'seat': 1,
        'cards': [12, 13, 30, 31, 54],
        'phoenixRank': 5,
      });
    });

    test('a Phoenix single gets its rank from the play under it', () {
      final king = combo('Kj');
      final onKing = TrickPlay(1, combo('Phx').playedOn(king));
      expect(onKing.combination.rank2, 27);
      final decoded = TrickPlay.fromJson(
        throughText(onKing.toJson()),
        on: king,
      );
      expect(decoded, onKing);
      expect(decoded.combination.rank2, 27);
      // A led Phoenix has the rank 1.5.
      final led = TrickPlay.fromJson(throughText(onKing.toJson()));
      expect(led.combination.rank2, 3);
    });

    test('cards that form no combination are a FormatException', () {
      Map<String, Object?> json(List<int> cards, {int? phoenixRank}) => {
        'seat': 0,
        'cards': cards,
        'phoenixRank': phoenixRank,
      };
      final bad = <Object?>[
        json([]),
        json([0, 4]),
        json([0, 0]),
        json([44, 54]),
        json([44, 54], phoenixRank: 12),
        json([44], phoenixRank: 13),
        json([12, 13, 30, 31, 54], phoenixRank: 7),
        json([12, 13, 30, 31, 54], phoenixRank: 15),
        {
          'seat': 4,
          'cards': [44],
          'phoenixRank': null,
        },
        {
          'seat': 0,
          'cards': [44],
        },
        {
          'cards': [44],
          'phoenixRank': null,
        },
      ];
      for (final value in bad) {
        expect(
          () => TrickPlay.fromJson(throughText(value)),
          throwsFormat,
          reason: '$value',
        );
      }
    });
  });

  group('AD-8 JSON form of a finished trick (E01-REQ-41)', () {
    final king = combo('Kj');
    final tricks = [
      FinishedTrick(plays: [TrickPlay(2, combo('Dog'))], takenBy: 2),
      FinishedTrick(
        plays: [
          TrickPlay(0, king),
          TrickPlay(1, combo('Phx').playedOn(king)),
          TrickPlay(3, combo('Dra')),
        ],
        takenBy: 2,
      ),
      FinishedTrick(
        plays: [
          TrickPlay(1, combo('5j 5s 9p 9r Phx', phoenixAs: 5)),
          TrickPlay(2, combo('6j 6s Tp Tr Phx')),
          TrickPlay(1, combo('2j 2s 2p 2r')),
        ],
        takenBy: 1,
      ),
    ];

    test('a finished trick comes back equal from its JSON text', () {
      for (final trick in tricks) {
        final json = trick.toJson();
        expect(json.keys, ['plays', 'takenBy']);
        final decoded = FinishedTrick.fromJson(throughText(json));
        expect(decoded, trick);
        expect(decoded.hashCode, trick.hashCode);
        expect(decoded.toString(), trick.toString());
        expect(decoded.wonBy, trick.wonBy);
        expect(
          [for (final play in decoded.plays) play.combination.rank2],
          [for (final play in trick.plays) play.combination.rank2],
        );
        expect(() => decoded.plays.clear(), throwsUnsupportedError);
      }
      expect(tricks[0].toJson(), {
        'plays': [
          {
            'seat': 2,
            'cards': [53],
            'phoenixRank': null,
          },
        ],
        'takenBy': 2,
      });
      // The Phoenix on the King counts as 13.5, as in the open trick.
      final decoded = FinishedTrick.fromJson(throughText(tricks[1].toJson()));
      expect(decoded.plays[1].combination.rank2, 27);
    });

    test('malformed input is a FormatException', () {
      final json = tricks[1].toJson();
      final bad = <Object?>[
        null,
        'x',
        <Object?>[],
        <String, Object?>{},
        // A trick has at least one play.
        {'plays': <Object?>[], 'takenBy': 0},
        {...json, 'takenBy': 4},
        {...json, 'takenBy': -1},
        {...json, 'takenBy': '2'},
        {...json, 'takenBy': null},
        {...json}..remove('takenBy'),
        {...json}..remove('plays'),
        {...json, 'plays': 'Kj'},
        {
          ...json,
          'plays': [
            {
              'seat': 0,
              'cards': [44, 45, 46],
              'phoenixRank': 13,
            },
          ],
        },
        replaced(json, ['plays', 0, 'seat'], 4),
        replaced(json, ['plays', 1, 'cards', 0], 56),
      ];
      for (final value in bad) {
        expect(
          () => FinishedTrick.fromJson(throughText(value)),
          throwsFormat,
          reason: '$value',
        );
      }
      var rejected = 0;
      for (final trick in tricks) {
        rejected += sweep(trick.toJson(), FinishedTrick.fromJson);
      }
      expect(rejected, greaterThan(100));
    });
  });

  group('AD-8 JSON form of a game state', () {
    test('the game states of random matches come back equal from their '
        'JSON text, in every phase', () {
      final phases = <Phase, int>{};
      var states = 0;
      var phoenixOnSingle = 0;
      var phoenixInSet = 0;
      var openExchanges = 0;
      var wishes = 0;
      var results = 0;
      var withTricks = 0;
      var dragonTricksGiven = 0;
      var phoenixInFinishedTrick = 0;
      for (var seed = 0; seed < 12; seed++) {
        final match = playRandomMatch(seed);
        expect(match.states.last.phase, Phase.matchEnd);
        for (final state in match.states) {
          final text = jsonEncode(state.toJson());
          final decoded = GameState.fromJson(jsonDecode(text));
          expect(decoded, state, reason: 'seed $seed: $state');
          expect(decoded.hashCode, state.hashCode);
          expect(decoded.toString(), state.toString());
          // The same text again: the form of an equal state is equal.
          expect(jsonEncode(decoded.toJson()), text);
          // The engine goes on from the decoded state as from the first.
          for (var seat = 0; seat < seatCount; seat++) {
            expect(legalMoves(decoded, seat), legalMoves(state, seat));
          }
          states++;
          phases[state.phase] = (phases[state.phase] ?? 0) + 1;
          for (final play in state.trick) {
            final combination = play.combination;
            if (combination.isPhoenixSingle && combination.rank2 > 3) {
              phoenixOnSingle++;
            }
            if (combination.phoenixRank != null) phoenixInSet++;
          }
          if (state.exchanges.contains(null) &&
              state.exchanges.any((cards) => cards != null)) {
            openExchanges++;
          }
          if (state.wish != null) wishes++;
          if (state.result != null) results++;
          // E01-REQ-41: the finished tricks come back with the state.
          expect(decoded.tricks, state.tricks);
          if (state.tricks.isNotEmpty) withTricks++;
          for (final trick in state.tricks) {
            if (trick.takenBy != trick.wonBy) dragonTricksGiven++;
            for (final play in trick.plays) {
              final combination = play.combination;
              if (combination.isPhoenixSingle && combination.rank2 > 3) {
                phoenixInFinishedTrick++;
              }
            }
          }
        }
        // The moves of the match come back equal too.
        for (final (_, move) in match.moves) {
          expect(Move.fromJson(throughText(move.toJson())), move);
        }
      }
      expect(states, greaterThan(1000));
      for (final phase in Phase.values) {
        expect(phases[phase] ?? 0, greaterThan(0), reason: phase.name);
      }
      expect(phoenixOnSingle, greaterThan(0));
      expect(phoenixInSet, greaterThan(0));
      expect(openExchanges, greaterThan(0));
      expect(wishes, greaterThan(0));
      expect(results, greaterThan(0));
      expect(withTricks, greaterThan(1000));
      expect(dragonTricksGiven, greaterThan(0));
      expect(phoenixInFinishedTrick, greaterThan(0));
    });

    test('a decoded game state plays on like the first one', () {
      final match = playRandomMatch(3);
      // Decode after every move and apply the next move to the copy.
      var state = GameState.fromJson(throughText(match.states.first.toJson()));
      for (var i = 0; i < match.moves.length; i++) {
        final (seat, move) = match.moves[i];
        state = GameState.fromJson(
          throughText(accept(state, seat, move).toJson()),
        );
        expect(state, match.states[i + 1], reason: 'move $i');
      }
      expect(state.phase, Phase.matchEnd);
    });

    test('positions with both readings of the Phoenix come back equal', () {
      final king = combo('Kj');
      final states = [
        playing(
          hands: ['2j', '3j', '4j', '5j'],
          turn: 2,
          trick: [
            TrickPlay(0, king),
            TrickPlay(1, combo('Phx').playedOn(king)),
          ],
          passes: [],
          wish: 9,
        ),
        playing(
          hands: ['2j', '3j', '4j', '5j'],
          turn: 1,
          trick: [TrickPlay(0, combo('Phx'))],
        ),
        playing(
          hands: ['2j', '3j', '4j', '5j'],
          turn: 3,
          trick: [
            TrickPlay(0, combo('5j 5s 9p 9r Phx', phoenixAs: 5)),
            TrickPlay(1, combo('6j 6s Tp Tr Phx')),
          ],
          passes: [2],
          finishOrder: [],
        ),
        playing(
          hands: ['2j', '', '4j', '5j'],
          turn: 2,
          trick: [TrickPlay(0, combo('5j 6s 7p 8r Phx', phoenixAs: 4))],
          finishOrder: [1],
          won: ['', 'Kj Ks', '', 'Dra'],
          calls: [
            TichuCall.tichu,
            TichuCall.grandTichu,
            TichuCall.none,
            TichuCall.none,
          ],
        ),
      ];
      // The same positions with finished tricks in the round.
      final finished = [
        FinishedTrick(plays: [TrickPlay(3, combo('Dog'))], takenBy: 3),
        FinishedTrick(
          plays: [
            TrickPlay(1, king),
            TrickPlay(2, combo('Phx').playedOn(king)),
            TrickPlay(3, combo('Dra')),
          ],
          takenBy: 0,
        ),
        FinishedTrick(
          plays: [TrickPlay(0, combo('5j 6s 7p 8r Phx', phoenixAs: 4))],
          takenBy: 0,
        ),
      ];
      states.addAll([
        for (final state in [...states]) state.copyWith(tricks: finished),
      ]);
      for (final state in states) {
        final decoded = GameState.fromJson(throughText(state.toJson()));
        expect(decoded, state);
        expect(decoded.toString(), state.toString());
        expect(
          [for (final play in decoded.trick) play.combination.phoenixAs],
          [for (final play in state.trick) play.combination.phoenixAs],
        );
        expect(decoded.tricks, state.tricks);
        expect(
          [
            for (final trick in decoded.tricks)
              for (final play in trick.plays) play.combination.rank2,
          ],
          [
            for (final trick in state.tricks)
              for (final play in trick.plays) play.combination.rank2,
          ],
        );
      }
    });

    test('the form is plain JSON with every field and the schema version', () {
      final json = newGame(const MatchSetup(seed: 9)).toJson();
      expect(json.keys, [
        'schemaVersion',
        'setup',
        'roundIndex',
        'totals',
        'rounds',
        'phase',
        'hands',
        'grandTichuDecided',
        'calls',
        'exchanges',
        'turn',
        'trick',
        'passes',
        'won',
        'tricks',
        'wish',
        'finishOrder',
        'result',
        'readyForNextRound',
      ]);
      expect(json['schemaVersion'], 3);
      expect(json['tricks'], isEmpty);
      expect(json['rounds'], isEmpty);
      // The setup inside a game state carries no version of its own.
      expect(json['setup'], {'seed': 9, 'targetPoints': 1000});
      expect(json['phase'], 'grandTichu');
      expect(json['calls'], ['none', 'none', 'none', 'none']);
      expect(json['exchanges'], [null, null, null, null]);
      expect((json['hands']! as List).first, everyElement(isA<int>()));
    });

    test('an unknown schema version is a FormatException', () {
      final json = newGame(const MatchSetup(seed: 9)).toJson();
      for (final version in [0, 1, 2, 4, 99, '3', null, 3.5, 3.0]) {
        expect(
          () => GameState.fromJson(
            throughText({...json, 'schemaVersion': version}),
          ),
          throwsFormat,
          reason: '$version',
        );
      }
      expect(
        () =>
            GameState.fromJson(throughText({...json}..remove('schemaVersion'))),
        throwsFormat,
      );
    });

    test('the schema version before is a FormatException: a game state of '
        'version 2 has no finished rounds, and no decoder migrates it', () {
      final state = playRandomMatch(1).states.firstWhere(
        (state) => state.rounds.isNotEmpty && state.trick.isNotEmpty,
      );
      final json = state.toJson();
      expect(GameState.fromJson(throughText(json)), state);
      // The form that the engine wrote before this version.
      final before = {...json, 'schemaVersion': 2}..remove('rounds');
      expect(() => GameState.fromJson(throughText(before)), throwsFormat);
      // Also with the new field, and also the new version without it.
      expect(
        () => GameState.fromJson(throughText({...json, 'schemaVersion': 2})),
        throwsFormat,
      );
      expect(
        () => GameState.fromJson(throughText({...json}..remove('rounds'))),
        throwsFormat,
      );
      // A move and a match setup of version 2 are unreadable too.
      expect(
        () => Move.fromJson(const {'schemaVersion': 2, 'type': 'pass'}),
        throwsFormat,
      );
      expect(
        () => MatchSetup.fromJson(const {
          'schemaVersion': 2,
          'seed': 7,
          'targetPoints': 1000,
        }),
        throwsFormat,
      );
    });

    test('a missing field and a wrong type are a FormatException', () {
      final state = playRandomMatch(1).states.firstWhere(
        (state) =>
            state.trick.length > 1 &&
            state.result != null &&
            state.rounds.isNotEmpty &&
            state.tricks.isNotEmpty,
      );
      final json = state.toJson();
      for (final key in json.keys) {
        expect(
          () => GameState.fromJson(throughText({...json}..remove(key))),
          throwsFormat,
          reason: 'without $key',
        );
        for (final value in ['x', 1.5, true]) {
          expect(
            () => GameState.fromJson(throughText({...json, key: value})),
            throwsFormat,
            reason: '$key: $value',
          );
        }
      }
      for (final value in [null, 'x', 7, <Object?>[], <String, Object?>{}]) {
        expect(() => GameState.fromJson(value), throwsFormat);
      }
    });

    test('a value out of range is a FormatException', () {
      final state =
          playing(
            hands: ['2j', '3j', '4j', '5j'],
            turn: 2,
            trick: [TrickPlay(1, combo('Kj'))],
            passes: [0],
            finishOrder: [],
            wish: 9,
          ).copyWith(
            exchanges: [cs('6j 7j 8j'), cs('6s 7s 8s'), cs('6p 7p 8p'), null],
            result: const RoundResult(
              cardPoints: [60, 40],
              callPoints: [0, 0],
              doubleVictory: false,
            ),
          );
      final json = state.toJson();
      expect(GameState.fromJson(throughText(json)), state);
      final changes = <String, Object?>{
        'roundIndex': -1,
        'totals': [0, 0, 0],
        'phase': 'paused',
        'hands': [
          [0],
          [4],
          [8],
        ],
        'grandTichuDecided': [true, true, true, true, true],
        'calls': ['none', 'none', 'none', 'small'],
        'exchanges': [
          [16, 20],
          null,
          null,
          null,
        ],
        'turn': 4,
        'passes': [0, 4],
        'won': [
          <int>[],
          <int>[],
          <int>[],
          [56],
        ],
        'wish': 15,
        'finishOrder': [-1],
        'readyForNextRound': [false, false, false],
        'trick': [
          {
            'seat': 1,
            'cards': [44, 45, 46],
            'phoenixRank': 13,
          },
        ],
        'result': {
          'cardPoints': [60],
          'callPoints': [0, 0],
          'doubleVictory': false,
        },
        'setup': {'seed': 0},
        'tricks': [
          {'plays': <Object?>[], 'takenBy': 0},
        ],
        'rounds': [
          {
            'score': [60, 40],
            'calls': ['none', 'none', 'none', 'none'],
            'first': 4,
          },
        ],
      };
      expect(changes.keys.toSet().difference(json.keys.toSet()), isEmpty);
      changes.forEach((key, value) {
        expect(
          () => GameState.fromJson(throughText({...json, key: value})),
          throwsFormat,
          reason: '$key: $value',
        );
      });
      Map<String, Object?> trick(int seat, List<int> cards, int takenBy) => {
        'plays': [
          {'seat': seat, 'cards': cards, 'phoenixRank': null},
        ],
        'takenBy': takenBy,
      };
      expect(
        GameState.fromJson(
          throughText({
            ...json,
            'tricks': [
              trick(1, [44], 1),
            ],
          }),
        ).tricks,
        [
          FinishedTrick(plays: [TrickPlay(1, combo('Kj'))], takenBy: 1),
        ],
      );
      for (final tricks in <Object?>[
        [
          trick(1, [44], 4),
        ],
        [
          trick(4, [44], 1),
        ],
        [
          trick(1, [56], 1),
        ],
        [
          trick(1, [44, 0], 1),
        ],
        [
          trick(1, [44], 1),
          7,
        ],
        {'plays': <Object?>[], 'takenBy': 0},
      ]) {
        expect(
          () => GameState.fromJson(throughText({...json, 'tricks': tricks})),
          throwsFormat,
          reason: '$tricks',
        );
      }
      for (final hands in [
        [
          [0],
          [4],
          [8],
          [-1],
        ],
        [
          [0],
          [4],
          [8],
          [56],
        ],
        [
          [0],
          [4],
          [8],
          ['12'],
        ],
        [
          [0],
          [4],
          [8],
          12,
        ],
      ]) {
        expect(
          () => GameState.fromJson(throughText({...json, 'hands': hands})),
          throwsFormat,
          reason: '$hands',
        );
      }
    });

    test('a decoder throws nothing but a FormatException', () {
      final match = playRandomMatch(2);
      final picked = <Phase, GameState>{};
      for (final state in match.states) {
        // The richest state of each phase: the longest open trick, and
        // then the one with more finished tricks.
        final best = picked[state.phase];
        if (best == null ||
            state.trick.length > best.trick.length ||
            (state.trick.length == best.trick.length &&
                state.tricks.length > best.tricks.length)) {
          picked[state.phase] = state;
        }
      }
      expect(picked.keys.toSet(), Phase.values.toSet());
      var rejected = 0;
      for (final state in picked.values) {
        rejected += sweep(state.toJson(), GameState.fromJson);
      }
      expect(rejected, greaterThan(1000));
    });

    test('the lists of a decoded game state cannot be changed', () {
      final state = GameState.fromJson(
        throughText(playRandomMatch(1).states[40].toJson()),
      );
      expect(() => state.hands[0].add(Card.dragon), throwsUnsupportedError);
      expect(() => state.hands.add(const []), throwsUnsupportedError);
      expect(() => state.totals[0] = 5, throwsUnsupportedError);
      expect(() => state.won[1].clear(), throwsUnsupportedError);
      expect(() => state.trick.clear(), throwsUnsupportedError);
      expect(() => state.passes.add(0), throwsUnsupportedError);
      final withTricks = GameState.fromJson(
        throughText(
          playRandomMatch(1).states
              .firstWhere((state) => state.tricks.length > 1)
              .toJson(),
        ),
      );
      expect(() => withTricks.tricks.removeLast(), throwsUnsupportedError);
      expect(
        () => withTricks.tricks.first.plays.clear(),
        throwsUnsupportedError,
      );
    });
  });
}
