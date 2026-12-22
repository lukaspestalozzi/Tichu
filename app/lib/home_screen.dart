import 'package:material_ui/material_ui.dart';
import 'package:tichu_table/tichu_table.dart' show GameSession;

import 'app.dart';
import 'l10n/app_localizations.dart';
import 'match/match_screen.dart';
import 'saved_match.dart';

/// The first screen: it starts a solo match, and it continues the saved
/// match when one exists (E01-REQ-38).
///
/// With a saved match "Continue" is the main button, and "New match" asks
/// before it replaces the saved match. After a stored match that the app
/// could not read, the screen says so in one line (E01-REQ-39).
class HomeScreen extends StatefulWidget {
  const HomeScreen({
    super.key,
    required this.newSession,
    required this.resumeSession,
    required this.savedMatch,
  });

  final SessionFactory newSession;
  final ResumeFactory resumeSession;

  /// The saved match. The screen follows its changes: it shows "Continue"
  /// when the player comes back from a match that has not ended.
  final SavedMatchStore savedMatch;

  @override
  State<HomeScreen> createState() => _HomeScreenState();
}

class _HomeScreenState extends State<HomeScreen> {
  void _open(GameSession session) {
    Navigator.of(context).push(
      MaterialPageRoute<void>(
        builder: (context) => MatchScreen(session: session),
      ),
    );
  }

  void _continue() {
    final store = widget.savedMatch;
    final snapshot = store.snapshot;
    if (snapshot == null) return;
    // One session for each tap: a route can build its screen more than
    // once.
    _open(widget.resumeSession(snapshot, store.sink()));
  }

  Future<void> _newMatch() async {
    final store = widget.savedMatch;
    // A tap before the end of the read at the start: the app must know
    // whether a saved match exists.
    if (!store.loaded) {
      await store.ready;
      if (!mounted) return;
    }
    if (store.snapshot != null) {
      final replace = await _askReplace();
      if (replace != true || !mounted) return;
    }
    // The first snapshot of the new match takes the place of the saved
    // match.
    _open(widget.newSession(store.sink()));
  }

  /// True when the player wants a new match in place of the saved one.
  Future<bool?> _askReplace() => showDialog<bool>(
    context: context,
    builder: (context) {
      final l10n = AppLocalizations.of(context);
      return AlertDialog(
        title: Text(l10n.replaceQuestion),
        content: Text(l10n.replaceWarning),
        actions: [
          TextButton(
            key: const Key('replace-confirm'),
            onPressed: () => Navigator.of(context).pop(true),
            child: Text(l10n.replaceConfirm),
          ),
          FilledButton(
            key: const Key('replace-cancel'),
            onPressed: () => Navigator.of(context).pop(false),
            child: Text(l10n.replaceCancel),
          ),
        ],
      );
    },
  );

  @override
  Widget build(BuildContext context) {
    final l10n = AppLocalizations.of(context);
    final theme = Theme.of(context);
    return Scaffold(
      body: SafeArea(
        child: Center(
          child: SingleChildScrollView(
            child: ListenableBuilder(
              listenable: widget.savedMatch,
              builder: (context, _) {
                final store = widget.savedMatch;
                final hasSavedMatch = store.snapshot != null;
                return Column(
                  mainAxisSize: MainAxisSize.min,
                  children: [
                    Text(l10n.appTitle, style: theme.textTheme.displayMedium),
                    const SizedBox(height: 4),
                    Text(l10n.homeSubtitle, style: theme.textTheme.bodyLarge),
                    const SizedBox(height: 24),
                    if (store.unreadable) ...[
                      Padding(
                        padding: const EdgeInsets.symmetric(horizontal: 24),
                        child: Text(
                          l10n.saveUnreadable,
                          key: const Key('save-unreadable'),
                          textAlign: TextAlign.center,
                          style: theme.textTheme.bodyMedium?.copyWith(
                            color: theme.colorScheme.error,
                          ),
                        ),
                      ),
                      const SizedBox(height: 12),
                    ],
                    if (hasSavedMatch) ...[
                      FilledButton(
                        key: const Key('continue-match'),
                        onPressed: _continue,
                        child: Text(l10n.continueMatch),
                      ),
                      const SizedBox(height: 8),
                      OutlinedButton(
                        key: const Key('new-match'),
                        onPressed: _newMatch,
                        child: Text(l10n.newMatch),
                      ),
                    ] else
                      FilledButton(
                        key: const Key('new-match'),
                        onPressed: _newMatch,
                        child: Text(l10n.newMatch),
                      ),
                  ],
                );
              },
            ),
          ),
        ),
      ),
    );
  }
}
