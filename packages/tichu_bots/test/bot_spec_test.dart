import 'dart:convert';

import 'package:test/test.dart';
import 'package:tichu_bots/tichu_bots.dart';

void main() {
  group('BotSpec', () {
    test('is plain data with value equality', () {
      const spec = BotSpec(botId: 'random', seed: 7);
      expect(spec.level, 0);
      expect(spec.information, InformationAccess.seatView);
      expect(spec, const BotSpec(botId: 'random', seed: 7, level: 0));
      expect(spec.hashCode, const BotSpec(botId: 'random', seed: 7).hashCode);
      expect(spec, isNot(const BotSpec(botId: 'random', seed: 8)));
      expect(spec, isNot(const BotSpec(botId: 'random', seed: 7, level: 1)));
      expect(spec, isNot(const BotSpec(botId: 'other', seed: 7)));
      expect(spec.toString(), 'BotSpec(random, level 0, seed 7, seatView)');
    });

    test('E02-REQ-13: the playout count is part of the value', () {
      const spec = BotSpec(botId: 'search', seed: 7, level: 2, playouts: 20);
      expect(spec.playouts, 20);
      expect(
        const BotSpec(botId: 'search', seed: 7, level: 2).playouts,
        isNull,
      );
      expect(
        spec,
        const BotSpec(botId: 'search', seed: 7, level: 2, playouts: 20),
      );
      expect(
        spec.hashCode,
        const BotSpec(
          botId: 'search',
          seed: 7,
          level: 2,
          playouts: 20,
        ).hashCode,
      );
      expect(
        spec,
        isNot(const BotSpec(botId: 'search', seed: 7, level: 2, playouts: 21)),
      );
      expect(spec, isNot(const BotSpec(botId: 'search', seed: 7, level: 2)));
      expect(
        spec.toString(),
        'BotSpec(search, level 2, seed 7, seatView, 20 playouts)',
      );
    });

    test('E02-REQ-15: the time budget is part of the value', () {
      const second = Duration(seconds: 1);
      const spec = BotSpec(botId: 'search', seed: 7, level: 2, budget: second);
      expect(spec.budget, second);
      expect(spec.playouts, isNull);
      expect(const BotSpec(botId: 'search', seed: 7, level: 2).budget, isNull);
      expect(
        spec,
        const BotSpec(botId: 'search', seed: 7, level: 2, budget: second),
      );
      expect(
        spec.hashCode,
        const BotSpec(
          botId: 'search',
          seed: 7,
          level: 2,
          budget: Duration(milliseconds: 1000),
        ).hashCode,
      );
      expect(
        spec,
        isNot(
          const BotSpec(
            botId: 'search',
            seed: 7,
            level: 2,
            budget: Duration(seconds: 4),
          ),
        ),
      );
      expect(
        spec.hashCode,
        isNot(
          const BotSpec(
            botId: 'search',
            seed: 7,
            level: 2,
            budget: Duration(seconds: 4),
          ).hashCode,
        ),
      );
      expect(spec, isNot(const BotSpec(botId: 'search', seed: 7, level: 2)));
      expect(
        spec.toString(),
        'BotSpec(search, level 2, seed 7, seatView, budget 1000 ms)',
      );
      expect(
        const BotSpec(
          botId: 'search',
          seed: 7,
          level: 3,
          playouts: 20,
          budget: Duration(seconds: 4),
        ).toString(),
        'BotSpec(search, level 3, seed 7, seatView, 20 playouts, '
        'budget 4000 ms)',
      );
    });

    test('"seat view" is the only information access value', () {
      expect(InformationAccess.values, [InformationAccess.seatView]);
    });
  });

  group('AD-8 JSON form of a bot specification', () {
    test('a bot specification comes back equal from its JSON text', () {
      for (final spec in const [
        BotSpec(botId: 'random', seed: 7),
        BotSpec(botId: 'random', seed: 0, level: 3),
        BotSpec(botId: 'genius', seed: 7065600000001, level: 12),
        BotSpec(botId: '', seed: -5),
      ]) {
        final text = jsonEncode(spec.toJson());
        expect(BotSpec.fromJson(jsonDecode(text)), spec);
      }
      expect(const BotSpec(botId: 'random', seed: 7).toJson(), {
        'botId': 'random',
        'level': 0,
        'seed': 7,
        'information': 'seatView',
      });
    });

    test('E02-REQ-13: a playout count comes back from the JSON text, and a '
        'specification with no count writes no key for it', () {
      const withCount = BotSpec(
        botId: 'search',
        seed: 7,
        level: 2,
        playouts: 20,
      );
      expect(withCount.toJson(), {
        'botId': 'search',
        'level': 2,
        'seed': 7,
        'information': 'seatView',
        'playouts': 20,
      });
      expect(
        BotSpec.fromJson(jsonDecode(jsonEncode(withCount.toJson()))),
        withCount,
      );
      for (final count in [1, 2, 1000000]) {
        final spec = BotSpec(botId: 'search', seed: 1, playouts: count);
        expect(BotSpec.fromJson(jsonDecode(jsonEncode(spec.toJson()))), spec);
      }

      const noCount = BotSpec(botId: 'search', seed: 7, level: 2);
      expect(noCount.toJson().containsKey('playouts'), isFalse);
      expect(noCount.toJson().keys, ['botId', 'level', 'seed', 'information']);
      final back = BotSpec.fromJson(jsonDecode(jsonEncode(noCount.toJson())));
      expect(back, noCount);
      expect(back.playouts, isNull);
    });

    test('the JSON form of a bot specification of before the search bot '
        'reads as "no count"', () {
      // The text as the version before this field wrote it.
      const saved =
          '{"botId":"random","level":0,"seed":7,"information":"seatView"}';
      final spec = BotSpec.fromJson(jsonDecode(saved));
      expect(spec, const BotSpec(botId: 'random', seed: 7));
      expect(spec.playouts, isNull);
      // And the text of today is the same text.
      expect(jsonEncode(spec.toJson()), saved);
    });

    test('a playout count below 1 or of a wrong type is a '
        'FormatException', () {
      final json = const BotSpec(botId: 'search', seed: 7, level: 2).toJson();
      for (final count in <Object?>[
        0,
        -1,
        -20,
        1.5,
        '20',
        true,
        null,
        <int>[],
      ]) {
        expect(
          () => BotSpec.fromJson(
            jsonDecode(jsonEncode({...json, 'playouts': count})),
          ),
          throwsA(isA<FormatException>()),
          reason: 'playouts: $count',
        );
      }
    });

    test('E02-REQ-15: a time budget comes back from the JSON text in whole '
        'milliseconds, and a specification with no budget writes no key for '
        'it', () {
      const withBudget = BotSpec(
        botId: 'search',
        seed: 7,
        level: 2,
        budget: Duration(seconds: 1),
      );
      expect(withBudget.toJson(), {
        'botId': 'search',
        'level': 2,
        'seed': 7,
        'information': 'seatView',
        'budgetMs': 1000,
      });
      expect(
        BotSpec.fromJson(jsonDecode(jsonEncode(withBudget.toJson()))),
        withBudget,
      );
      for (final milliseconds in [1, 250, 4000, 3600000]) {
        final spec = BotSpec(
          botId: 'search',
          seed: 1,
          level: 3,
          budget: Duration(milliseconds: milliseconds),
        );
        expect(spec.toJson()['budgetMs'], milliseconds);
        expect(BotSpec.fromJson(jsonDecode(jsonEncode(spec.toJson()))), spec);
      }
      // A count and a budget in one specification.
      const both = BotSpec(
        botId: 'search',
        seed: 7,
        level: 3,
        playouts: 20,
        budget: Duration(seconds: 4),
      );
      expect(both.toJson().keys, [
        'botId',
        'level',
        'seed',
        'information',
        'playouts',
        'budgetMs',
      ]);
      expect(BotSpec.fromJson(jsonDecode(jsonEncode(both.toJson()))), both);

      const noBudget = BotSpec(botId: 'search', seed: 7, level: 2);
      expect(noBudget.toJson().containsKey('budgetMs'), isFalse);
      final back = BotSpec.fromJson(jsonDecode(jsonEncode(noBudget.toJson())));
      expect(back, noBudget);
      expect(back.budget, isNull);
    });

    test('AD-8: the JSON form of a bot specification of before the time '
        'budget reads as "no budget"', () {
      // The texts as the version before this field wrote them.
      const saved = [
        '{"botId":"heuristic","level":1,"seed":7,"information":"seatView"}',
        '{"botId":"search","level":2,"seed":7,"information":"seatView",'
            '"playouts":80}',
      ];
      for (final text in saved) {
        final spec = BotSpec.fromJson(jsonDecode(text));
        expect(spec.budget, isNull);
        // And the text of today is the same text.
        expect(jsonEncode(spec.toJson()), text);
      }
    });

    test('a time budget below 1 ms, one above 1 hour, one that is no whole '
        'number or one of a wrong type is a FormatException', () {
      final json = const BotSpec(botId: 'search', seed: 7, level: 2).toJson();
      for (final budget in <Object?>[
        0,
        -1,
        -1000,
        // Above the longest budget. The last value would wrap to a negative
        // time in microseconds.
        3600001,
        9223372036854776,
        9223372036854775807,
        0.5,
        1.5,
        1000.5,
        '1000',
        true,
        null,
        <int>[],
        <String, Object?>{},
      ]) {
        expect(
          () => BotSpec.fromJson(
            jsonDecode(jsonEncode({...json, 'budgetMs': budget})),
          ),
          throwsA(isA<FormatException>()),
          reason: 'budgetMs: $budget',
        );
      }
    });

    test('a time budget that the JSON form cannot hold is an ArgumentError '
        'of toJson', () {
      for (final budget in const [
        Duration.zero,
        Duration(microseconds: 999),
        Duration(microseconds: 1500),
        Duration(milliseconds: -5),
        Duration(hours: 1, milliseconds: 1),
      ]) {
        final spec = BotSpec(botId: 'search', seed: 7, budget: budget);
        expect(BotSpec.isWholeBudget(budget), isFalse, reason: '$budget');
        expect(spec.toJson, throwsArgumentError, reason: '$budget');
      }
      expect(BotSpec.isWholeBudget(const Duration(milliseconds: 1)), isTrue);
      expect(BotSpec.isWholeBudget(const Duration(seconds: 4)), isTrue);
      expect(BotSpec.isWholeBudget(BotSpec.maxBudget), isTrue);
      expect(BotSpec.maxBudget, const Duration(hours: 1));
    });

    test('malformed input is a FormatException', () {
      final json = const BotSpec(botId: 'random', seed: 7).toJson();
      final bad = <Object?>[
        null,
        'random',
        7,
        <Object?>[],
        <String, Object?>{},
        for (final key in json.keys) {...json}..remove(key),
        for (final key in json.keys) {...json, key: null},
        for (final key in json.keys) {...json, key: 1.5},
        for (final key in json.keys) {...json, key: true},
        {...json, 'botId': 7},
        {...json, 'level': -1},
        {...json, 'level': '0'},
        {...json, 'seed': '7'},
        {...json, 'information': 'everything'},
        {...json, 'information': 0},
      ];
      for (final value in bad) {
        expect(
          () => BotSpec.fromJson(jsonDecode(jsonEncode(value))),
          throwsA(isA<FormatException>()),
          reason: '$value',
        );
      }
    });
  });

  group('createBot', () {
    test('builds the random bot from its specification alone', () {
      const spec = BotSpec(botId: 'random', seed: 7);
      final bot = createBot(spec);
      expect(bot, isA<RandomBot>());
      expect(bot.spec, spec);
      expect(RandomBot.id, 'random');
    });

    test('builds a bot for each bot id of the ladder, with its level', () {
      expect(botLevels.keys, ['random', 'heuristic', 'search', 'expert']);
      for (final MapEntry(key: botId, value: level) in botLevels.entries) {
        final spec = BotSpec(botId: botId, level: level, seed: 7);
        expect(createBot(spec).spec, spec);
      }
      expect(RandomBot.level, 0);
      expect(HeuristicBot.level, 1);
      expect(SearchBot.level, 2);
      // The app numbers its second level of the search bot 3.
      expect(ExpertBot.level, 4);
    });

    test('builds the search bot with the playout count of its '
        'specification', () {
      const spec = BotSpec(botId: 'search', seed: 7, level: 2, playouts: 3);
      final bot = createBot(spec);
      expect(bot, isA<SearchBot>());
      expect(bot.spec, spec);
      expect((bot as SearchBot).playouts, 3);
      expect(SearchBot.id, 'search');
    });

    test('E02-REQ-15: builds the search bot with the time budget of its '
        'specification and no count: a search by time', () {
      const spec = BotSpec(
        botId: 'search',
        seed: 7,
        level: 3,
        budget: Duration(seconds: 4),
      );
      final bot = createBot(spec);
      expect(bot, isA<SearchBot>());
      expect(bot.spec, spec);
      expect((bot as SearchBot).playouts, isNull);
      // The bots that do not search count no deals.
      expect(
        createBot(const BotSpec(botId: 'random', seed: 7)),
        isNot(isA<DealCounter>()),
      );
      expect(
        createBot(const BotSpec(botId: 'heuristic', seed: 7, level: 1)),
        isNot(isA<DealCounter>()),
      );
      expect(bot, isA<DealCounter>());
    });

    test('throws on an unknown bot id', () {
      expect(
        () => createBot(const BotSpec(botId: 'genius', seed: 7)),
        throwsArgumentError,
      );
    });
  });
}
