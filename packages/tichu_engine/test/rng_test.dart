import 'package:test/test.dart';
import 'package:tichu_engine/tichu_engine.dart';

void main() {
  test('the raw sequence is xorshift32 (13, 17, 5)', () {
    final rng = Rng.fromState(1);
    expect(rng.nextUint32(), 270369);
    expect(rng.nextUint32(), 67634689);
    expect(rng.nextUint32(), 2647435461);
    expect(rng.nextUint32(), 307599695);
  });

  test('the same seed gives the same numbers', () {
    final a = Rng(42);
    final b = Rng(42);
    for (var i = 0; i < 100; i++) {
      expect(a.nextUint32(), b.nextUint32());
    }
  });

  test('seeds and round indexes give different sequences', () {
    final starts = <int>{};
    for (var seed = 0; seed < 50; seed++) {
      starts.add(Rng(seed).nextUint32());
      for (var round = 0; round < 20; round++) {
        starts.add(Rng.forRound(seed, round).nextUint32());
      }
    }
    expect(starts, hasLength(50 * 21));
  });

  // Pins the numbers, so a change of the generator cannot pass unseen: a
  // saved match and a simulation seed must give the same deal for ever.
  test('golden values', () {
    final rng = Rng(1);
    expect([for (var i = 0; i < 3; i++) rng.nextUint32()], _goldenSeed1);
    final round = Rng.forRound(1, 3);
    expect([for (var i = 0; i < 3; i++) round.nextUint32()], _goldenRound);
  });

  test('nextInt stays in range and reaches every value', () {
    final rng = Rng(7);
    final counts = List<int>.filled(6, 0);
    for (var i = 0; i < 6000; i++) {
      counts[rng.nextInt(6)]++;
    }
    for (final count in counts) {
      expect(count, inInclusiveRange(850, 1150));
    }
    expect(rng.nextInt(1), 0);
    expect(() => rng.nextInt(0), throwsArgumentError);
  });

  test('shuffle keeps the elements', () {
    final list = List<int>.generate(56, (i) => i);
    Rng(3).shuffle(list);
    expect(list, isNot(List<int>.generate(56, (i) => i)));
    expect(list.toSet(), hasLength(56));
  });
}

const _goldenSeed1 = [524866043, 2877414208, 2380002740];
const _goldenRound = [348779350, 2127029991, 3245587114];
