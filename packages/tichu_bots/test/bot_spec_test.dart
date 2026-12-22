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
      expect(botLevels.keys, ['random', 'heuristic', 'search']);
      for (final MapEntry(key: botId, value: level) in botLevels.entries) {
        final spec = BotSpec(botId: botId, level: level, seed: 7);
        expect(createBot(spec).spec, spec);
      }
      expect(RandomBot.level, 0);
      expect(HeuristicBot.level, 1);
      expect(SearchBot.level, 2);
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

    test('throws on an unknown bot id', () {
      expect(
        () => createBot(const BotSpec(botId: 'genius', seed: 7)),
        throwsArgumentError,
      );
    });
  });
}
