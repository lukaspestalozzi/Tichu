import 'dart:math' as math;

import 'package:material_ui/material_ui.dart' hide Card;
import 'package:tichu_engine/tichu_engine.dart' show Card;
import 'package:tichu_table/tichu_table.dart'
    show BotHolder, GameSession, HumanHolder, SessionView, TableSnapshot;

import 'app.dart';
import 'bot_levels.dart';
import 'l10n/app_localizations.dart';
import 'level_screen.dart';
import 'look.dart';
import 'match/card_face.dart';
import 'match/match_screen.dart';
import 'match/texts.dart';
import 'saved_match.dart';
import 'solo.dart';

/// The first screen: it starts a solo match, and it continues the saved
/// match when one exists (E01-REQ-38).
///
/// With a saved match "Continue" is the main button and says where the
/// match stands (E05-REQ-44), and "New match" asks before it replaces the
/// saved match. After a stored match that the app
/// could not read, the screen says so in one line (E01-REQ-39).
///
/// "New match" leads to the level screen, where the player chooses a bot
/// level for each bot seat (E02-REQ-07). The game session is made at
/// "Start match" there, so a saved match stays until then. The state of
/// this screen remembers the chosen levels while the app runs.
///
/// An app with Bluetooth has the entry "Play with friends" under "New
/// match": it leads to the Bluetooth tables nearby (E03-REQ-42). The saved
/// solo match stays as it is.
class HomeScreen extends StatefulWidget {
  const HomeScreen({
    super.key,
    required this.newSession,
    required this.resumeSession,
    required this.savedMatch,
    this.botLevels = appBotLevels,
    this.tables,
    this.linkTest,
  });

  /// Builds the screen "Play with friends" with the bot levels of the
  /// level screen (E03-REQ-42). Null for an app with no Bluetooth: the
  /// screen then shows no entry for it.
  final Widget Function(BuildContext context, List<BotLevel> levels)? tables;

  /// Builds the link test (E03-REQ-35). Null for an app with no link test:
  /// the screen then shows no entry for it.
  final WidgetBuilder? linkTest;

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

  /// "Round 4, 240 : 160": where the saved match stands, the own team
  /// first.
  Widget _standing(AppLocalizations l10n, TableSnapshot snapshot) {
    final state = snapshot.state;
    final own = snapshot.holders.indexWhere((h) => h is HumanHolder) % 2;
    final (ours, theirs) = (state.totals[own], state.totals[1 - own]);
    final round = l10n.roundNumber(state.roundIndex + 1);
    return Text(
      '$round, ${l10n.scoreTotals(pointsText(ours), pointsText(theirs))}',
      key: const Key('saved-standing'),
      semanticsLabel: '$round, ${l10n.scoreTotalsLabel(ours, theirs)}',
      style: Theme.of(context).textTheme.bodyLarge,
    );
  }

  @override
  Widget build(BuildContext context) {
    final l10n = AppLocalizations.of(context);
    final theme = Theme.of(context);
    return MediaQuery.withClampedTextScaling(
      maxScaleFactor: 1.15,
      child: Scaffold(
        body: Wood(
          child: SafeArea(
            child: Row(
              children: [
                const Expanded(
                  flex: 62,
                  child: Padding(
                    padding: EdgeInsets.all(16),
                    child: FittedBox(fit: BoxFit.scaleDown, child: _Fan()),
                  ),
                ),
                Expanded(
                  flex: 38,
                  child: Center(
                    child: SingleChildScrollView(
                      padding: const EdgeInsets.only(right: 12),
                      child: ListenableBuilder(
                        listenable: widget.savedMatch,
                        builder: (context, _) => _menu(l10n, theme.textTheme),
                      ),
                    ),
                  ),
                ),
              ],
            ),
          ),
        ),
      ),
    );
  }

  Widget _menu(AppLocalizations l10n, TextTheme theme) {
    final store = widget.savedMatch;
    final snapshot = store.snapshot;
    const width = 184.0;
    const height = 44.0;
    // With a saved match, or the line on a save that cannot be read, and
    // the entry of the Bluetooth table the menu has its most lines: it
    // then stands closer, to fit a small phone.
    final close =
        (snapshot != null || store.unreadable) && widget.tables != null;
    // The line on the save is 5 lines high in German.
    final tight = close && store.unreadable;
    return Align(
      alignment: Alignment.centerLeft,
      child: SizedBox(
        width: width,
        child: Column(
          mainAxisSize: MainAxisSize.min,
          crossAxisAlignment: CrossAxisAlignment.stretch,
          children: [
            FittedBox(
              fit: BoxFit.scaleDown,
              alignment: Alignment.centerLeft,
              child: Text(
                l10n.appTitle,
                style: theme.displayMedium?.copyWith(fontSize: 64, height: 1.2),
              ),
            ),
            SizedBox(height: tight ? 4 : (close ? 8 : 12)),
            if (store.unreadable) ...[
              Text(
                l10n.saveUnreadable,
                key: const Key('save-unreadable'),
                style: theme.bodyMedium?.copyWith(color: Look.wish),
              ),
              SizedBox(height: tight ? 4 : 12),
            ],
            if (snapshot != null) ...[
              SizedBox(
                height: height,
                child: FilledButton(
                  key: const Key('continue-match'),
                  onPressed: _continue,
                  child: Text(l10n.continueMatch),
                ),
              ),
              const SizedBox(height: 6),
              _standing(l10n, snapshot),
              SizedBox(height: close ? 8 : 18),
              SizedBox(
                height: height,
                child: OutlinedButton(
                  key: const Key('new-match'),
                  onPressed: _newMatch,
                  child: Text(l10n.newMatch),
                ),
              ),
            ] else
              SizedBox(
                height: height,
                child: FilledButton(
                  key: const Key('new-match'),
                  onPressed: _newMatch,
                  child: Text(l10n.newMatch),
                ),
              ),
            if (widget.tables case final tables?) ...[
              SizedBox(height: close ? 6 : 8),
              SizedBox(
                height: height,
                child: OutlinedButton(
                  key: const Key('play-with-friends'),
                  // The levels with the limits of the last "Start match".
                  onPressed: () => Navigator.of(context).push(
                    MaterialPageRoute<void>(
                      builder: (context) => tables(context, _levels),
                    ),
                  ),
                  child: FittedBox(
                    fit: BoxFit.scaleDown,
                    child: Text(l10n.playWithFriends),
                  ),
                ),
              ),
            ],
            if (widget.linkTest case final linkTest?) ...[
              SizedBox(height: close ? 0 : 6),
              TextButton(
                key: const Key('link-test'),
                onPressed: () =>
                    Navigator.of(context)
                        .push(MaterialPageRoute<void>(builder: linkTest)),
                child: Text(l10n.linkTest),
              ),
            ],
          ],
        ),
      ),
    );
  }
}

/// The 4 special cards of the deck in a fan: the picture of the home
/// screen.
class _Fan extends StatelessWidget {
  const _Fan();

  static const double _card = 124;

  @override
  Widget build(BuildContext context) => ExcludeSemantics(
    child: SizedBox(
      width: 392,
      height: 236,
      child: Stack(
        children: [
          for (final (card, degrees, x, y) in [
            (Card.dog, -15.0, -116.0, 14.0),
            (Card.phoenix, -5.0, -42.0, -4.0),
            (Card.dragon, 5.0, 34.0, -4.0),
            (Card.mahJong, 15.0, 108.0, 14.0),
          ])
            Positioned(
              left: 196 + x - _card / 2,
              top: (236 - CardFace.heightFor(_card)) / 2 + y,
              child: Transform.rotate(
                angle: degrees * math.pi / 180,
                child: CardFace(card: card, width: _card),
              ),
            ),
        ],
      ),
    ),
  );
}
