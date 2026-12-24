import 'package:flutter/services.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:material_ui/material_ui.dart';
import 'package:tichu_app/app_log.dart';
import 'package:tichu_app/l10n/app_localizations.dart';
import 'package:tichu_app/log_screen.dart';
import 'package:tichu_app/look.dart';

import 'support.dart';

/// The screen of the app log (story 2 of E04).
void main() {
  /// What the clipboard holds, and whether it refuses the next text.
  String? clipboard;
  late bool refuses;

  setUp(() {
    clipboard = null;
    refuses = false;
  });

  Future<void> pumpLog(
    WidgetTester tester,
    AppLog log, {
    String locale = 'en',
  }) async {
    final messenger = tester.binding.defaultBinaryMessenger;
    messenger.setMockMethodCallHandler(SystemChannels.platform, (call) async {
      if (call.method == 'Clipboard.setData') {
        if (refuses) throw PlatformException(code: 'error', message: 'no room');
        clipboard = (call.arguments as Map)['text'] as String;
      }
      return null;
    });
    addTearDown(
      () => messenger.setMockMethodCallHandler(SystemChannels.platform, null),
    );
    await tester.runAsync(loadPhoneFont);
    tester.view.physicalSize = phoneSize;
    tester.view.devicePixelRatio = 1;
    addTearDown(tester.view.reset);
    await tester.pumpWidget(
      MaterialApp(
        locale: Locale(locale),
        localizationsDelegates: AppLocalizations.localizationsDelegates,
        supportedLocales: AppLocalizations.supportedLocales,
        theme: woodTheme,
        home: LogScreen(log: log),
      ),
    );
    await tester.pumpAndSettle();
  }

  AppLog logOf(int lines) {
    final log = AppLog(now: () => DateTime.utc(2026, 12, 24));
    for (var i = 1; i <= lines; i++) {
      log.add('line $i.');
    }
    return log;
  }

  Finder line(int i) => find.text('2026-12-24T00:00:00.000Z line $i.');

  testWidgets('E04-REQ-18: 200 lines, oldest first, with the last line in '
      'view; the first one is at the other end', (tester) async {
    await pumpLog(tester, logOf(200));
    expect(line(200).hitTestable(), findsOneWidget);
    expect(
      tester.getRect(line(199)).bottom,
      lessThanOrEqualTo(tester.getRect(line(200)).top),
    );
    expect(line(1), findsNothing);
    await tester.fling(byKey('log-lines'), const Offset(0, 9000), 9000);
    await tester.pumpAndSettle();
    expect(line(1).hitTestable(), findsOneWidget);
    expect(byKey('log-empty'), findsNothing);
  });

  testWidgets('a short log starts at the top of the paper', (tester) async {
    await pumpLog(tester, logOf(2));
    final paper = tester.getRect(byKey('log-paper'));
    expect(tester.getRect(line(1)).top - paper.top, lessThan(20));
    expect(tester.getRect(line(2)).top, greaterThan(paper.top));
  });

  for (final (locale, text) in [
    ('en', 'The log has no lines yet.'),
    ('de', 'Das Protokoll hat noch keine Zeilen.'),
  ]) {
    testWidgets('E04-REQ-18: an empty log says so, and "Copy log" is off '
        '($locale)', (tester) async {
      await pumpLog(tester, logOf(0), locale: locale);
      expect(textOf(tester, 'log-empty'), text);
      expect(
        tester.widget<ButtonStyleButton>(byKey('log-copy')).onPressed,
        isNull,
      );
      expect(byKey('log-back').hitTestable(), findsOneWidget);
    });
  }

  for (final (locale, copied, refused) in [
    ('en', 'Log copied', 'The log was not copied'),
    ('de', 'Protokoll kopiert', 'Das Protokoll wurde nicht kopiert'),
  ]) {
    testWidgets('E04-REQ-19, E04-REQ-20: "Copy log" puts every line on the '
        'clipboard and says so; a clipboard that refuses costs one log line '
        '($locale)', (tester) async {
      final log = logOf(200);
      final lines = log.lines;
      await pumpLog(tester, log, locale: locale);
      expect(byKey('log-copy-result'), findsNothing);
      await tester.tap(byKey('log-copy'));
      await tester.pumpAndSettle();
      expect(clipboard, lines.join('\n'));
      expect(textOf(tester, 'log-copy-result'), copied);
      expect(log.lines, lines);

      refuses = true;
      await tester.tap(byKey('log-copy'));
      await tester.pumpAndSettle();
      expect(textOf(tester, 'log-copy-result'), refused);
      expect(tester.takeException(), isNull);
      expect(log.lines, hasLength(201));
      expect(log.lines.last, contains('no room'));
      // The new line is on the screen too.
      expect(find.textContaining('no room').hitTestable(), findsOneWidget);
    });
  }
}
