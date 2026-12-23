import 'package:material_ui/material_ui.dart';
import 'package:tichu_table/tichu_table.dart'
    show BotHolder, GameSession, SessionView;

import 'app.dart';
import 'bot_levels.dart';
import 'l10n/app_localizations.dart';
import 'level_screen.dart';
import 'look.dart';
import 'match/match_screen.dart';
import 'saved_match.dart';
import 'solo.dart';

/// The first screen: it starts a solo match, and it continues the saved
/// match when one exists (E01-REQ-38).
///
/// With a saved match "Continue" is the main button, and "New match" asks
/// before it replaces the saved match. After a stored match that the app
/// could not read, the screen says so in one line (E01-REQ-39).
///
/// "New match" leads to the level screen, where the player chooses a bot
/// level for each bot seat (E02-REQ-07). The game session is made at
/// "Start match" there, so a saved match stays until then. The state of
/// this screen remembers the chosen levels while the app runs.
class HomeScreen extends StatefulWidget {
  const HomeScreen({
    super.key,
    required this.newSession,
    required this.resumeSession,
    required this.savedMatch,
    this.botLevels = appBotLevels,
  });

  final SessionFactory newSession;
  final ResumeFactory resumeSession;

  /// The bot levels that the level screen offers.
  final List<BotLevel> botLevels;

  /// The saved match. The screen follows its changes: it shows "Continue"
  /// when the player comes back from a match that has not ended.
  final SavedMatchStore savedMatch;

  @override
  State<HomeScreen> createState() => _HomeScreenState();
}

class _HomeScreenState extends State<HomeScreen> {
  /// The level of each bot seat in the order of [botSeatPlaces]: the choice
  /// of the last "Start match", and "Rules" for every seat before the
  /// first one. The app does not store it (E04 adds the settings).
  List<BotLevel> _chosenLevels = List.filled(
    botSeatPlaces.length,
    defaultBotLevel,
  );

  /// The levels of the level screen, with the limits of the last "Start
  /// match" (E02-REQ-22), kept in the same way.
  late List<BotLevel> _levels = widget.botLevels;

  /// The target points of the last "Start match", kept in the same way.
  int _targetPoints = soloTargetPoints;

  void _open(GameSession session) =>
      Navigator.of(context).push(_match(session));

  MaterialPageRoute<void> _match(GameSession session) =>
      MaterialPageRoute<void>(
        builder: (context) =>
            MatchScreen(session: session, onPlayAgain: _playAgain),
      );

  /// A new match with the bots and the target points of the match that has
  /// [ended] takes the place of its screen (E05-REQ-43). The bots come from
  /// that match, so it works after "Continue" too.
  void _playAgain(SessionView ended) {
    final session = widget.newSession((
      bots: {
        for (final (seat, holder) in ended.holders.indexed)
          if (holder is BotHolder)
            seat: BotLevel.of(holder.spec, widget.botLevels),
      },
      targetPoints: ended.view.targetPoints,
    ), widget.savedMatch.sink());
    Navigator.of(context).pushReplacement(_match(session));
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
    // The level screen makes no session: a saved match stays until the
    // player starts the new match there.
    final chosen = await Navigator.of(context).push(
      MaterialPageRoute<LevelChoice>(
        builder: (context) => LevelScreen(
          levels: _levels,
          initial: _chosenLevels,
          targetPoints: _targetPoints,
        ),
      ),
    );
    if (chosen == null || !mounted) return;
    _chosenLevels = chosen.levels;
    _levels = chosen.offered;
    _targetPoints = chosen.targetPoints;
    // The player has seat 0, so the place of a bot seat on the screen is
    // its seat number. The first snapshot of the new match takes the place
    // of the saved match.
    _open(
      widget.newSession((
        bots: {
          for (var i = 0; i < botSeatPlaces.length; i++)
            botSeatPlaces[i]: chosen.levels[i],
        },
        targetPoints: chosen.targetPoints,
      ), store.sink()),
    );
  }

  /// True when the player wants a new match in place of the saved one.
  Future<bool?> _askReplace() => showPaper<bool>(context, (context) {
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
  });

  @override
  Widget build(BuildContext context) {
    final l10n = AppLocalizations.of(context);
    final theme = Theme.of(context);
    return Scaffold(
      body: Wood(
        child: SafeArea(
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
      ),
    );
  }
}
