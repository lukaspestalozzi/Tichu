// Helpers that the tests of the heuristic bot and of the search bot share.

import 'package:test/test.dart';
import 'package:tichu_bots/tichu_bots.dart';
import 'package:tichu_engine/tichu_engine.dart';

const Duration budget = Duration(seconds: 5);

BotSpec heuristicSpec(int seed) =>
    BotSpec(botId: HeuristicBot.id, level: HeuristicBot.level, seed: seed);

/// One request to a recorded bot and its answer.
typedef Asked = ({BotRequest request, Move? move});

/// What the recorded bots of some matches were asked, and how the matches
/// ended.
class Recording {
  final asked = <Asked>[];

  /// The game state behind each entry of [asked]. A bot never gets it.
  final states = <GameState>[];
  int matches = 0;
  int finished = 0;
}

/// Plays the match with [seed] to its end and adds every request to a
/// recorded bot to [recording]. [botIds] names the bot of each seat. The
/// recorded bots are the bots with the id [recordedBotId]. A search bot
/// gets the playout count [playouts].
///
/// The loop asks the bots as the table does: the call request of the
/// exchange, then the optional moves, then the first seat that must act.
/// Fails when the engine rejects a move of a bot.
Future<void> record(
  Recording recording, {
  required int seed,
  required List<String> botIds,
  int targetPoints = 1000,
  String recordedBotId = HeuristicBot.id,
  int? playouts,
}) async {
  final bots = [
    for (var seat = 0; seat < seatCount; seat++)
      createBot(
        BotSpec(
          botId: botIds[seat],
          level: botLevels[botIds[seat]]!,
          seed: seed * 4 + seat,
          playouts: botIds[seat] == SearchBot.id ? playouts : null,
        ),
      ),
  ];
  var state = newGame(MatchSetup(seed: seed, targetPoints: targetPoints));
  var callRound = -1;
  final callAsked = <int>{};

  Future<Move?> ask(int seat, {required bool mustAct}) async {
    final request = BotRequest(
      view: viewFor(state, seat),
      mustAct: mustAct,
      budget: budget,
    );
    final move = await bots[seat].chooseMove(request);
    if (bots[seat].spec.botId == recordedBotId) {
      recording.asked.add((request: request, move: move));
      recording.states.add(state);
    }
    return move;
  }

  var steps = 0;
  while (state.phase != Phase.matchEnd) {
    expect(++steps, lessThan(200000), reason: 'seed $seed does not end');
    final actors = seatsToAct(state);
    var seat = -1;
    Move? move;
    // The call request of the exchange, one time for each seat.
    if (state.phase == Phase.exchange &&
        state.exchanges.every((cards) => cards == null)) {
      if (callRound != state.roundIndex) {
        callRound = state.roundIndex;
        callAsked.clear();
      }
      for (var s = 0; s < seatCount && move == null; s++) {
        if (state.calls[s] != TichuCall.none || !callAsked.add(s)) continue;
        move = await ask(s, mustAct: false);
        seat = s;
        if (move != null) {
          expect(move, const CallTichu(), reason: 'call request, seed $seed');
        }
      }
    }
    // The optional moves: a Tichu call or a bomb out of turn.
    for (var s = 0; s < seatCount && move == null; s++) {
      if (actors.contains(s) || legalMoves(state, s).isEmpty) continue;
      move = await ask(s, mustAct: false);
      seat = s;
    }
    if (move == null) {
      seat = actors.first;
      move = await ask(seat, mustAct: true);
      expect(move, isNotNull, reason: 'seat $seat must act, seed $seed');
    }
    final result = apply(state, seat, move!);
    if (result is! Accepted) fail('seed $seed, seat $seat, $move: $result');
    state = result.state;
  }
  recording.matches++;
  if (state.winningTeam != null) recording.finished++;
}

/// The situation of a request, by the names of the I/O matrix of the story.
String situationOf(BotRequest request) {
  final view = request.view;
  switch (view.phase) {
    case Phase.grandTichu:
      return 'grandTichu';
    case Phase.exchange:
      return request.mustAct ? 'exchange' : 'callRequest';
    case Phase.dragonGift:
      return request.mustAct ? 'dragonGift' : 'optional in dragonGift';
    case Phase.roundEnd:
      return 'nextRound';
    case Phase.matchEnd:
      return 'matchEnd';
    case Phase.playing:
      break;
  }
  if (!request.mustAct) {
    final moves = legalMovesInView(view);
    final call = moves.contains(const CallTichu());
    final bomb = moves.any((move) => move is PlayCards);
    return bomb ? 'optional bomb' : (call ? 'optional call' : 'optional');
  }
  final wish = view.wish != null ? ', open wish' : '';
  if (view.trick.isEmpty) return 'lead$wish';
  return 'answer to ${view.trick.last.combination.type.name}$wish';
}

/// A view for seat 0 with [hand], by default in the phase `playing` with
/// seat 0 at turn. The other seats hold [others] cards each: the lowest
/// cards that are free. The bot cannot see them.
SeatView viewOf(
  String hand, {
  Phase phase = Phase.playing,
  List<(int, String)> trick = const [],
  List<int> others = const [5, 5, 5],
  List<TichuCall> calls = noCalls,
  int? turn = 0,
  int? wish,
  List<int> finishOrder = const [],
  List<bool> ready = const [false, false, false, false],
}) {
  final cards = parseCards(hand);
  final used = {...cards, for (final (_, play) in trick) ...parseCards(play)};
  final free = [
    for (final card in fullDeck())
      if (!used.contains(card)) card,
  ];
  var next = 0;
  final hands = [
    cards,
    for (final count in others) [for (var i = 0; i < count; i++) free[next++]],
  ];
  final plays = <TrickPlay>[];
  for (final (seat, play) in trick) {
    final combination = classify(parseCards(play))!;
    plays.add(
      TrickPlay(
        seat,
        combination.playedOn(plays.isEmpty ? null : plays.last.combination),
      ),
    );
  }
  final state = GameState(
    setup: const MatchSetup(seed: 0),
    phase: phase,
    hands: hands,
    calls: calls,
    turn: turn,
    trick: plays,
    wish: wish,
    finishOrder: finishOrder,
    readyForNextRound: ready,
  );
  return viewFor(state, 0);
}

const List<TichuCall> noCalls = [
  TichuCall.none,
  TichuCall.none,
  TichuCall.none,
  TichuCall.none,
];

/// The calls of a round in which only [seat] has made [call].
List<TichuCall> callOf(int seat, TichuCall call) => [
  for (var s = 0; s < seatCount; s++) s == seat ? call : TichuCall.none,
];
