import 'package:flutter_test/flutter_test.dart';
import 'package:material_ui/material_ui.dart';
import 'package:tichu_app/app.dart';
import 'package:tichu_app/app_log.dart';
import 'package:tichu_app/ble/bluetooth_parts.dart';
import 'package:tichu_app/storage.dart';

import 'ble/fake_ble.dart';
import 'support.dart';
import 'table/table_support.dart';

/// The offer of the home screen to go back to a table (E03-REQ-51). The
/// way from the offer to the table: `table/tables_screen_test.dart`.
void main() {
  const record = '{"schema": 1, "deviceId": "host-1", "name": "Berta"}';

  Future<void> pumpHome(
    WidgetTester tester,
    AppStorage storage, {
    bool bluetooth = true,
  }) async {
    final radio = FakeRadio();
    await tester.pumpWidget(
      TichuApp(
        key: UniqueKey(),
        storage: storage,
        locale: const Locale('en'),
        bluetooth: bluetooth
            ? BluetoothParts(
                peripheral: radio.peripheral('this-phone'),
                central: radio.central('this-phone'),
                keepScreenOn: (_) async {},
              )
            : null,
      ),
    );
    await tester.pumpAndSettle();
  }

  MemoryStorage stored(String value) =>
      playerStorage('aaaa000000000000', 'Anna')..values[tableRejoinKey] = value;

  testWidgets('no record: no sheet', (tester) async {
    await pumpHome(tester, playerStorage('aaaa000000000000', 'Anna'));
    expect(byKey('rejoin-offer'), findsNothing);
    expect(byKey('new-match'), findsOneWidget);
  });

  testWidgets('a tap beside the sheet is no answer: the record stays for '
      'the next start, and this start asks no more', (tester) async {
    final storage = stored(record);
    await pumpHome(tester, storage);
    expect(byKey('rejoin-offer'), findsOneWidget);
    await tester.tapAt(const Offset(5, 5));
    await tester.pumpAndSettle();
    expect(byKey('rejoin-offer'), findsNothing);
    expect(storage.values[tableRejoinKey], record);

    // To another screen and back.
    await tester.tap(byKey('new-match'));
    await tester.pumpAndSettle();
    await tester.binding.handlePopRoute();
    await tester.pumpAndSettle();
    expect(byKey('new-match'), findsOneWidget);
    expect(byKey('rejoin-offer'), findsNothing);

    await pumpHome(tester, storage);
    expect(byKey('rejoin-offer'), findsOneWidget);
  });

  testWidgets('AD-8: a record that cannot be read: no sheet, the record is '
      'gone, and the log has a line', (tester) async {
    for (final value in ['no JSON', '{"schema": 2}']) {
      final storage = stored(value);
      final before = appLog.lines.length;
      await pumpHome(tester, storage);
      expect(byKey('rejoin-offer'), findsNothing);
      expect(storage.values.containsKey(tableRejoinKey), isFalse);
      expect(
        appLog.lines.skip(before).where((line) => line.contains('rejoin')),
        hasLength(1),
      );
    }
  });

  testWidgets('a storage that fails: no sheet, a log line, and the home '
      'screen works', (tester) async {
    final before = appLog.lines.length;
    await pumpHome(tester, _BrokenRejoin());
    expect(tester.takeException(), isNull);
    expect(byKey('rejoin-offer'), findsNothing);
    expect(byKey('new-match'), findsOneWidget);
    expect(
      appLog.lines.skip(before).where((line) => line.contains('rejoin')),
      hasLength(1),
    );
  });

  testWidgets('an app with no Bluetooth offers no table and keeps the '
      'record', (tester) async {
    final storage = stored(record);
    await pumpHome(tester, storage, bluetooth: false);
    expect(byKey('rejoin-offer'), findsNothing);
    expect(storage.values[tableRejoinKey], record);
  });
}

/// A storage that cannot read the record for the rejoin offer.
class _BrokenRejoin implements AppStorage {
  @override
  Future<String?> read(String key) async =>
      key == tableRejoinKey ? throw StateError('the storage failed') : null;

  @override
  Future<void> write(String key, String value) async {}

  @override
  Future<void> delete(String key) async {}
}
