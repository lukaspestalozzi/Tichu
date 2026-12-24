import 'package:flutter/services.dart';
import 'package:material_ui/material_ui.dart';

import 'app_log.dart';
import 'l10n/app_localizations.dart';
import 'look.dart';
import 'match/styles.dart';
import 'match/table_layout.dart';

/// The app log on paper, the oldest line first, with the newest line in view
/// (E04-REQ-18). "Copy log" puts every line on the clipboard (E04-REQ-19).
/// The lines are English in every language.
class LogScreen extends StatefulWidget {
  /// The screen of [log], or of the log of the app.
  const LogScreen({super.key, this.log});

  final AppLog? log;

  @override
  State<LogScreen> createState() => _LogScreenState();
}

class _LogScreenState extends State<LogScreen> {
  AppLog get _log => widget.log ?? appLog;

  /// What the last "Copy log" did: true for a copy, false for a clipboard
  /// that refused. Null before the first one.
  bool? _copied;

  Future<void> _copy() async {
    bool copied;
    try {
      await Clipboard.setData(ClipboardData(text: _log.lines.join('\n')));
      copied = true;
    } on PlatformException catch (error) {
      // The clipboard belongs to the phone: it can refuse a long text
      // (E04-REQ-20).
      _log.add('the app log is not copied: $error');
      copied = false;
    }
    if (mounted) setState(() => _copied = copied);
  }

  @override
  Widget build(BuildContext context) {
    final l10n = AppLocalizations.of(context);
    final theme = Theme.of(context).textTheme;
    final lines = _log.lines;
    final text = sheetText.copyWith(fontSize: smallestText(context));
    return MediaQuery.withClampedTextScaling(
      maxScaleFactor: 1.15,
      child: Scaffold(
        key: const Key('log-screen'),
        body: Wood(
          child: SafeArea(
            child: Padding(
              padding: const EdgeInsets.fromLTRB(16, 8, 16, 4),
              child: Column(
                crossAxisAlignment: CrossAxisAlignment.stretch,
                children: [
                  Text(
                    l10n.appLog,
                    key: const Key('log-title'),
                    style: theme.titleLarge,
                    maxLines: 1,
                  ),
                  const SizedBox(height: 6),
                  Expanded(
                    child: OnPaper(
                      child: DecoratedBox(
                        key: const Key('log-paper'),
                        decoration: sheetDecoration,
                        child: lines.isEmpty
                            ? Center(
                                child: Text(
                                  l10n.appLogEmpty,
                                  key: const Key('log-empty'),
                                  style: text,
                                ),
                              )
                            // It starts at its end. A short log lies at the
                            // top of the paper.
                            : Container(
                                alignment: Alignment.topLeft,
                                padding: const EdgeInsets.symmetric(
                                  vertical: 8,
                                ),
                                child: ListView.builder(
                                  key: const Key('log-lines'),
                                  reverse: true,
                                  shrinkWrap: true,
                                  padding: const EdgeInsets.symmetric(
                                    horizontal: 16,
                                  ),
                                  itemCount: lines.length,
                                  itemBuilder: (context, index) => Text(
                                    lines[lines.length - 1 - index],
                                    style: text,
                                  ),
                                ),
                              ),
                      ),
                    ),
                  ),
                  const SizedBox(height: 6),
                  Row(
                    mainAxisAlignment: MainAxisAlignment.end,
                    spacing: 12,
                    children: [
                      SizedBox(
                        height: TableLayout.buttonHeight,
                        child: OutlinedButton(
                          key: const Key('log-back'),
                          onPressed: () => Navigator.of(context).pop(),
                          child: Text(l10n.settingsBack),
                        ),
                      ),
                      SizedBox(
                        height: TableLayout.buttonHeight,
                        child: FilledButton(
                          key: const Key('log-copy'),
                          onPressed: lines.isEmpty ? null : _copy,
                          child: Text(l10n.appLogCopy),
                        ),
                      ),
                    ],
                  ),
                  // The line keeps its place when it is empty: nothing
                  // moves after a copy.
                  Text(
                    switch (_copied) {
                      null => ' ',
                      true => l10n.appLogCopied,
                      false => l10n.appLogNotCopied,
                    },
                    key: _copied == null ? null : const Key('log-copy-result'),
                    textAlign: TextAlign.end,
                    style: text,
                  ),
                ],
              ),
            ),
          ),
        ),
      ),
    );
  }
}
