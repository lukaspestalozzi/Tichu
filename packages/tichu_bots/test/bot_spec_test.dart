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

    test('"seat view" is the only information access value', () {
      expect(InformationAccess.values, [InformationAccess.seatView]);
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

    test('throws on an unknown bot id', () {
      expect(
        () => createBot(const BotSpec(botId: 'genius', seed: 7)),
        throwsArgumentError,
      );
    });
  });
}
