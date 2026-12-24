import 'package:material_ui/material_ui.dart';

import '../l10n/app_localizations.dart';
import '../look.dart';
import '../player.dart';

/// Asks the player for the name that the others see at a table
/// (E03-REQ-39), on a paper sheet at the top of the screen: the keyboard
/// of a phone in landscape covers the lower half.
///
/// The field holds [initial] at the start, for a player that changes the name
/// (E04-REQ-16), or nothing.
///
/// Returns the name with no space around it, with 1 to [playerNameLength]
/// characters. Null when the player closes the sheet.
Future<String?> showNameSheet(BuildContext context, {String? initial}) =>
    showPaper<String>(context, (context) => _NameSheet(initial: initial));

class _NameSheet extends StatefulWidget {
  const _NameSheet({required this.initial});

  final String? initial;

  @override
  State<_NameSheet> createState() => _NameSheetState();
}

class _NameSheetState extends State<_NameSheet> {
  late final _text = TextEditingController(text: widget.initial);

  @override
  void dispose() {
    _text.dispose();
    super.dispose();
  }

  /// Closes the sheet with the name. Does nothing for a text that is no
  /// name: the button is off then.
  void _confirm() {
    final name = checkedPlayerName(_text.text);
    if (name != null) Navigator.of(context).pop(name);
  }

  @override
  Widget build(BuildContext context) {
    final l10n = AppLocalizations.of(context);
    final theme = Theme.of(context);
    return Dialog(
      alignment: Alignment.topCenter,
      insetPadding: const EdgeInsets.symmetric(horizontal: 12, vertical: 8),
      child: ConstrainedBox(
        key: const Key('name-sheet'),
        constraints: const BoxConstraints(maxWidth: 460),
        // A keyboard can leave less room than the sheet is high.
        child: SingleChildScrollView(
          padding: const EdgeInsets.fromLTRB(18, 10, 18, 12),
          child: Column(
            mainAxisSize: MainAxisSize.min,
            crossAxisAlignment: CrossAxisAlignment.start,
            children: [
              Text(
                l10n.playerNameTitle,
                style: theme.dialogTheme.titleTextStyle,
              ),
              const SizedBox(height: 8),
              Row(
                children: [
                  Expanded(
                    child: SizedBox(
                      height: 44,
                      child: TextField(
                        key: const Key('name-field'),
                        controller: _text,
                        autofocus: true,
                        // A character is what the player sees as one, as
                        // in [checkedPlayerName].
                        maxLength: playerNameLength,
                        textInputAction: TextInputAction.done,
                        textCapitalization: TextCapitalization.words,
                        autocorrect: false,
                        enableSuggestions: false,
                        style: const TextStyle(fontSize: 17, color: Look.ink),
                        cursorColor: Look.ink,
                        decoration: InputDecoration(
                          hintText: l10n.playerNameHint,
                          // The field shows no count of its characters.
                          counterText: '',
                          isDense: true,
                          contentPadding: const EdgeInsets.symmetric(
                            horizontal: 10,
                            vertical: 12,
                          ),
                          border: const OutlineInputBorder(
                            borderRadius: BorderRadius.all(Radius.circular(6)),
                          ),
                        ),
                        onChanged: (_) => setState(() {}),
                        // The key "done" of the keyboard is the button.
                        // With an empty name the keyboard stays.
                        onEditingComplete: _confirm,
                      ),
                    ),
                  ),
                  const SizedBox(width: 10),
                  SizedBox(
                    height: 44,
                    child: FilledButton(
                      key: const Key('name-confirm'),
                      onPressed: checkedPlayerName(_text.text) == null
                          ? null
                          : _confirm,
                      child: Text(l10n.playerNameConfirm),
                    ),
                  ),
                ],
              ),
            ],
          ),
        ),
      ),
    );
  }
}
