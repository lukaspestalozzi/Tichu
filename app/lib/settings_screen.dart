import 'dart:async';

import 'package:material_ui/material_ui.dart';

import 'app_log.dart';
import 'build_number.dart';
import 'l10n/app_localizations.dart';
import 'log_screen.dart';
import 'look.dart';
import 'match/styles.dart';
import 'match/table_layout.dart';
import 'player.dart';
import 'settings.dart';
import 'storage.dart';
import 'table/name_sheet.dart';

/// The settings of the app on one sheet of paper: the language
/// (E04-REQ-11), the switch of the memory helper (E04-REQ-14), the name of
/// the player (E04-REQ-16) and the way to the app log (E04-REQ-18).
///
/// Each change goes to [store] at once, which stores it (E04-REQ-09). The
/// match choices are not here: they stay on "Who sits where?".
class SettingsScreen extends StatefulWidget {
  const SettingsScreen({
    super.key,
    required this.store,
    required this.storage,
    this.buildNumber = ciBuildNumber,
  });

  /// The settings of the app.
  final SettingsStore store;

  /// Where the app keeps the name of the player.
  final AppStorage storage;

  /// The number of the CI run that built the app (E04-REQ-25). A test
  /// passes its own.
  final int? buildNumber;

  @override
  State<SettingsScreen> createState() => _SettingsScreenState();
}

class _SettingsScreenState extends State<SettingsScreen> {
  /// The stored name of the player. Null while [_nameRead] is false, and
  /// for a player with no name.
  String? _name;
  bool _nameRead = false;

  /// The read of the name at the start of the screen.
  late final Future<void> _reading = _readName();

  @override
  void initState() {
    super.initState();
    unawaited(_reading);
  }

  Future<void> _readName() async {
    final name = await readPlayerName(widget.storage, log: appLog.add);
    if (!mounted) return;
    setState(() {
      _name = name;
      _nameRead = true;
    });
  }

  /// Asks for the name and stores it. The player id stays. A storage that
  /// fails costs only the change: the screen keeps the old name.
  Future<void> _changeName() async {
    // The sheet opens with the stored name in its field.
    await _reading;
    // The player can have gone to another screen in the meantime, or the
    // sheet of a first tap is open.
    if (!mounted || !(ModalRoute.of(context)?.isCurrent ?? true)) return;
    final name = await showNameSheet(context, initial: _name);
    if (name == null) return;
    final String stored;
    try {
      stored = await storePlayerName(widget.storage, name, log: appLog.add);
    } on Object catch (error) {
      appLog.add('the player name is not stored: $error');
      return;
    }
    if (mounted) setState(() => _name = stored);
  }

  void _openLog() => unawaited(
    Navigator.of(context)
        .push(MaterialPageRoute<void>(builder: (context) => const LogScreen())),
  );

  @override
  Widget build(BuildContext context) {
    final l10n = AppLocalizations.of(context);
    return MediaQuery.withClampedTextScaling(
      maxScaleFactor: 1.15,
      child: Scaffold(
        key: const Key('settings-screen'),
        // The name sheet moves for the keyboard. The screen under it stays
        // as it is.
        resizeToAvoidBottomInset: false,
        body: Wood(
          child: SafeArea(
            child: Padding(
              padding: const EdgeInsets.fromLTRB(16, 8, 16, 8),
              child: Column(
                crossAxisAlignment: CrossAxisAlignment.stretch,
                children: [
                  Text(
                    l10n.settings,
                    key: const Key('settings-title'),
                    style: Theme.of(context).textTheme.titleLarge,
                    maxLines: 1,
                  ),
                  const SizedBox(height: 6),
                  Expanded(
                    child: Align(
                      alignment: Alignment.topCenter,
                      child: OnPaper(
                        child: DecoratedBox(
                          decoration: sheetDecoration,
                          child: Material(
                            type: MaterialType.transparency,
                            child: ListenableBuilder(
                              listenable: widget.store,
                              builder: (context, _) => _lines(context, l10n),
                            ),
                          ),
                        ),
                      ),
                    ),
                  ),
                  const SizedBox(height: 6),
                  Row(
                    spacing: 12,
                    children: [
                      Expanded(
                        child: Text(
                          buildText(l10n, widget.buildNumber),
                          key: const Key('settings-build'),
                          style: Theme.of(context).textTheme.bodyMedium
                              ?.copyWith(fontSize: smallestText(context)),
                          maxLines: 1,
                        ),
                      ),
                      _button(
                        'settings-back',
                        l10n.settingsBack,
                        () => Navigator.of(context).pop(),
                      ),
                    ],
                  ),
                ],
              ),
            ),
          ),
        ),
      ),
    );
  }

  Widget _lines(BuildContext context, AppLocalizations l10n) {
    final store = widget.store;
    final settings = store.settings;
    final text = sheetText.copyWith(fontSize: smallestText(context));
    final language = settings.language;
    return LayoutBuilder(
      builder: (context, constraints) {
        // 4 lines, with room for a finger and no more than looks like a
        // table on a large screen.
        final height = ((constraints.maxHeight - 8) / 4).clamp(48.0, 60.0);
        final label = constraints.maxWidth < 660 ? 112.0 : 150.0;
        Widget line(String? name, Widget child, {bool first = false}) =>
            DecoratedBox(
              decoration: BoxDecoration(
                border: first
                    ? null
                    : const Border(top: BorderSide(color: Look.line)),
              ),
              child: ConstrainedBox(
                constraints: BoxConstraints(minHeight: height),
                child: Row(
                  children: [
                    if (name != null)
                      SizedBox(
                        width: label,
                        child: Text(
                          name,
                          style: Theme.of(context).textTheme.titleSmall,
                        ),
                      ),
                    Expanded(child: child),
                  ],
                ),
              ),
            );
        return SingleChildScrollView(
          padding: const EdgeInsets.fromLTRB(16, 4, 16, 4),
          child: Column(
            mainAxisSize: MainAxisSize.min,
            children: [
              line(
                l10n.settingsLanguage,
                Row(
                  children: [
                    for (final (id, code, name) in [
                      ('phone', null, l10n.settingsLanguagePhone),
                      ('en', 'en', l10n.settingsLanguageEnglish),
                      ('de', 'de', l10n.settingsLanguageGerman),
                    ])
                      Expanded(
                        // "Phone language" is the longest name.
                        flex: code == null ? 5 : 4,
                        child: _LanguageChoice(
                          id: id,
                          name: name,
                          style: text,
                          chosen: language == code,
                          onTap: () =>
                              store.save(store.settings.withLanguage(code)),
                        ),
                      ),
                  ],
                ),
                first: true,
              ),
              // A screen reader hears the name and the line with the switch.
              MergeSemantics(
                child: line(
                  l10n.settingsMemoryHelper,
                  Row(
                    children: [
                      Expanded(
                        child: Text(
                          settings.memoryHelper
                              ? l10n.settingsMemoryHelperOn
                              : l10n.settingsMemoryHelperOff,
                          key: const Key('memory-helper-text'),
                          style: text,
                        ),
                      ),
                      const SizedBox(width: 12),
                      Switch(
                        key: const Key('memory-helper-switch'),
                        value: settings.memoryHelper,
                        activeThumbColor: Look.paper,
                        activeTrackColor: Look.ochreDark,
                        inactiveThumbColor: Look.edgeDark,
                        inactiveTrackColor: Look.paper,
                        onChanged: (on) =>
                            store.save(store.settings.withMemoryHelper(on: on)),
                      ),
                    ],
                  ),
                ),
              ),
              line(
                l10n.settingsPlayerName,
                Row(
                  children: [
                    Expanded(
                      child: Text(
                        _nameRead ? _name ?? l10n.settingsNoName : '',
                        key: const Key('settings-name'),
                        style: text,
                        maxLines: 1,
                        overflow: TextOverflow.ellipsis,
                      ),
                    ),
                    const SizedBox(width: 12),
                    _button(
                      'settings-change-name',
                      l10n.settingsChangeName,
                      _changeName,
                    ),
                  ],
                ),
              ),
              line(
                null,
                Align(
                  alignment: Alignment.centerLeft,
                  child: _button('settings-log', l10n.appLog, _openLog),
                ),
              ),
            ],
          ),
        );
      },
    );
  }

  Widget _button(String key, String text, VoidCallback onPressed) => SizedBox(
    height: TableLayout.buttonHeight,
    child: OutlinedButton(
      key: Key(key),
      onPressed: onPressed,
      child: Text(text),
    ),
  );
}

/// One choice of the language, with the radio of "Who sits where?". Its key
/// is `language-<id>`, that of its name `language-<id>-name`.
class _LanguageChoice extends StatelessWidget {
  _LanguageChoice({
    required this.id,
    required this.name,
    required this.style,
    required this.chosen,
    required this.onTap,
  }) : super(key: Key('language-$id'));

  final String id;
  final String name;
  final TextStyle style;
  final bool chosen;
  final VoidCallback onTap;

  @override
  Widget build(BuildContext context) => Semantics(
    inMutuallyExclusiveGroup: true,
    checked: chosen,
    label: name,
    onTap: onTap,
    excludeSemantics: true,
    child: InkWell(
      onTap: onTap,
      child: SizedBox(
        height: TableLayout.buttonHeight,
        child: Row(
          spacing: 6,
          children: [
            Icon(
              chosen
                  ? Icons.radio_button_checked
                  : Icons.radio_button_unchecked,
              size: 24,
              color: chosen ? Look.ochreDark : Look.edgeDark,
            ),
            Flexible(
              child: Text(
                name,
                key: Key('language-$id-name'),
                style: style,
                maxLines: 1,
                softWrap: false,
              ),
            ),
          ],
        ),
      ),
    ),
  );
}
