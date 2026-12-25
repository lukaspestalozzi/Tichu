import 'dart:convert';
import 'dart:io';

import 'package:test/test.dart';
import 'package:tichu_bots/src/neural/neural_bot.dart';
import 'package:tichu_bots/src/neural/trained_net.dart';
import 'package:tichu_bots/src/neural/trained_net.g.dart';
import 'package:tichu_bots/tichu_bots.dart';
import 'package:tichu_engine/tichu_engine.dart';

import '../tool/duel.dart' show playRoundToEnd;
import 'support.dart';

/// A bot that answers as [bot] does and notes each request with its answer.
final class Noted implements Bot {
  Noted(this.bot, this.asked);

  final Bot bot;
  final List<Asked> asked;

  @override
  BotSpec get spec => bot.spec;

  @override
  Future<Move?> chooseMove(BotRequest request) async {
    final move = await bot.chooseMove(request);
    asked.add((request: request, move: move));
    return move;
  }
}

void main() {
  group('the network of the expert level', () {
    test('the package holds the bytes of the weight file that it names', () {
      // The tests of a package run in the folder of the package.
      final file = File('../../$trainedNetSource');
      expect(file.existsSync(), isTrue, reason: trainedNetSource);
      expect(base64Decode(trainedNetBase64), file.readAsBytesSync());
    });
  });

  group('the expert bot of the ladder', () {
    BotSpec specOf(int seed) => BotSpec(
      botId: ExpertBot.id,
      level: ExpertBot.level,
      seed: seed,
      playouts: 2,
    );

    test('createBot builds it from its specification alone, with the '
        'network of the package in its 3 roles', () {
      expect(ExpertBot.id, 'expert');
      expect(ExpertBot.level, 4);
      expect(botLevels[ExpertBot.id], 4);
      final bot = createBot(specOf(7));
      expect(bot, isA<ExpertBot>());
      expect(bot.spec, specOf(7));
      final expert = bot as ExpertBot;
      expect(expert.caller, isA<NeuralBot>());
      expect(expert.adviser, same(expert.caller));
      expect(expert.adviser!.net, same(trainedNet));
      // The weight of the adviser is the deal limit.
      expect(expert.adviserDeals, 2);
      expect(expert.options.halving, isTrue);
      expect(expert.options.dealsFitCalls, isTrue);
      expect(expert.playerParams, same(HeuristicParams.tuned));
      // With no deal limit the search goes by time, to the most deals of
      // the search bot.
      final timed = createBot(
        const BotSpec(botId: ExpertBot.id, level: ExpertBot.level, seed: 7),
      );
      expect((timed as ExpertBot).adviserDeals, SearchBot.maxDeals);
    });

    test('it gives every answer of the bot that the lab measured '
        '(`expert:2:hega@mixnet:2:<weight file>` of the duel tool)', () async {
      final asked = <Asked>[];
      // A round of 4 bots, each built as the duel tool builds that bot.
      await playRoundToEnd(3, [
        for (var seat = 0; seat < seatCount; seat++)
          Noted(() {
            final network = NeuralBot(
              specOf(seat),
              trainedNet,
              playerParams: HeuristicParams.tuned,
            );
            return ExpertBot(
              specOf(seat),
              options: ExpertOptions.parse('hega'),
              playerParams: HeuristicParams.tuned,
              player: network,
              caller: network,
              adviser: network,
              adviserDeals: 2,
            );
          }(), asked),
      ]);
      expect(asked.length, greaterThan(60));
      final bots = [
        for (var seat = 0; seat < seatCount; seat++) createBot(specOf(seat)),
      ];
      for (final (:request, :move) in asked) {
        final bot = bots[request.view.seat] as ExpertBot;
        expect(bot.choose(request), move);
      }
      // The counts for the bot report: a search by count plays the deals
      // of its limit, 2 here, and no time limit ends it.
      for (final bot in bots.cast<ExpertBot>()) {
        expect(bot.searches, greaterThan(5));
        expect(bot.fewestDeals, 2);
        expect(bot.dealsPlayed, 2 * bot.searches);
        expect(bot.searchesEndedByTime, 0);
      }
    });
    test('a search by time gives the values of the adviser the weight that '
        'they have against the deals of a search by count: its answer does '
        'not depend on a deal limit that it does not reach', () async {
      final recording = Recording();
      const h = HeuristicBot.id;
      await record(recording, seed: 1, botIds: [h, h, h, h], targetPoints: 500);
      final network = NeuralBot(
        specOf(7),
        trainedNet,
        playerParams: HeuristicParams.tuned,
      );
      // A clock that moves by 1 ms with each read: the search reads it one
      // time after each deal, so it plays about 30 deals in its 36 ms.
      ExpertBot timed(int deals) => ExpertBot(
        BotSpec(
          botId: ExpertBot.id,
          level: ExpertBot.level,
          seed: 7,
          playouts: deals,
          budget: const Duration(milliseconds: 40),
        ),
        adviser: network,
        adviserDeals: deals.toDouble(),
        startClock: () {
          var time = Duration.zero;
          return () => time += const Duration(milliseconds: 1);
        },
      );
      final low = timed(1000);
      final high = timed(1000000);
      final search = SearchBot(specOf(7));
      var searched = 0;
      var differs = 0;
      for (var i = 0; i < recording.asked.length; i += 3) {
        final request = recording.asked[i].request;
        final view = request.view;
        // With 14 cards a Tichu call is open, and the adviser decides on it.
        if (view.phase != Phase.playing || view.hand.length == 14) continue;
        final candidates = search.candidatesOf(request, calls: false);
        if (candidates == null) continue;
        searched++;
        final answer = low.choose(request);
        expect(low.fewestDeals, lessThan(100));
        expect(high.choose(request), answer);
        // The move that the adviser alone would play.
        final values = network.valuesOf(
          request,
          candidates,
          candidates.indexOf(
            HeuristicBot(
              heuristicSpec(7),
              params: HeuristicParams.tuned,
            ).choose(request, mayCall: false),
          ),
        );
        var best = 0;
        for (var k = 1; k < values.length; k++) {
          if (values[k] > values[best]) best = k;
        }
        if (candidates[best] != answer) differs++;
      }
      expect(searched, greaterThan(40));
      // The deals have their say: a weight of 1,000 deals or more against
      // 30 deals would leave the choice to the adviser.
      expect(differs, greaterThan(5));
      // The counts for the bot report: the time ended every search far
      // below the deal limit.
      expect(low.searches, searched);
      expect(low.searchesEndedByTime, searched);
      expect(low.dealsPlayed, lessThan(100 * searched));
      expect(
        low.dealsPlayed,
        greaterThanOrEqualTo(low.fewestDeals! * searched),
      );
    });
  });
}
