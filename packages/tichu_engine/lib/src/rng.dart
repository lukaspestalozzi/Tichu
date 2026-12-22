/// A xorshift32 random number generator.
///
/// The generator uses 32-bit integer operations only, so the same seed gives
/// the same numbers on every platform (also on the web) and on every SDK
/// version. `dart:math` gives no such promise.
final class Rng {
  /// A generator for [seed]. Only the low 32 bits of the seed count.
  Rng(int seed) : _state = _nonZero(_mix(seed & _mask));

  /// A generator for one round of a match: a fresh sequence for each pair of
  /// [seed] and [roundIndex].
  Rng.forRound(int seed, int roundIndex)
    : _state = _nonZero(
        _mix((_mix(seed & _mask) ^ (roundIndex & _mask) ^ 0x9E3779B9) & _mask),
      );

  /// A generator that starts from a raw xorshift32 state (not 0).
  Rng.fromState(int state) : _state = _nonZero(state & _mask);

  static const int _mask = 0xFFFFFFFF;

  int _state;

  /// The next number, from 1 to 2^32 - 1.
  int nextUint32() {
    var x = _state;
    x ^= (x << 13) & _mask;
    x ^= x >> 17;
    x ^= (x << 5) & _mask;
    return _state = x;
  }

  /// A number from 0 to [max] - 1. Each value is equally likely.
  int nextInt(int max) {
    if (max < 1 || max > _mask) {
      throw ArgumentError.value(max, 'max', 'must be 1 to 2^32 - 1');
    }
    // Reject the top values that would make the low remainders more likely.
    final limit = 0x100000000 - (0x100000000 % max);
    while (true) {
      final value = nextUint32();
      if (value < limit) return value % max;
    }
  }

  /// True or false, each with the same chance.
  bool nextBool() => nextInt(2) == 0;

  /// Shuffles [list] in place (Fisher-Yates).
  void shuffle<T>(List<T> list) {
    for (var i = list.length - 1; i > 0; i--) {
      final j = nextInt(i + 1);
      final swap = list[i];
      list[i] = list[j];
      list[j] = swap;
    }
  }

  static int _nonZero(int state) => state == 0 ? 0x6D2B79F5 : state;

  /// The 32-bit finaliser of MurmurHash3. Spreads seeds that differ in few
  /// bits (1, 2, 3, ...) over the whole 32-bit range.
  static int _mix(int h) {
    h ^= h >> 16;
    h = _mul32(h, 0x85EBCA6B);
    h ^= h >> 13;
    h = _mul32(h, 0xC2B2AE35);
    h ^= h >> 16;
    return h;
  }

  /// The low 32 bits of [a] * [b]. No step exceeds 2^53, so the result is
  /// the same where an int is a JavaScript number.
  static int _mul32(int a, int b) {
    final low = (a & 0xFFFF) * b;
    final high = ((a >> 16) * b) & 0xFFFF;
    return (low + high * 0x10000) & _mask;
  }
}
