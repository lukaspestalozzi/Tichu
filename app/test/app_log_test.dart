import 'package:flutter_test/flutter_test.dart';
import 'package:tichu_app/app_log.dart';

void main() {
  test('the log keeps its newest lines, each with its time in UTC', () {
    final log = AppLog(
      maxLines: 3,
      now: () => DateTime.utc(2026, 12, 22, 9, 30),
    );
    for (var i = 1; i <= 5; i++) {
      log.add('line $i');
    }
    expect(log.lines, [
      '2026-12-22T09:30:00.000Z line 3',
      '2026-12-22T09:30:00.000Z line 4',
      '2026-12-22T09:30:00.000Z line 5',
    ]);
  });
}
