import 'package:material_ui/material_ui.dart';
import 'package:tichu_bots/tichu_bots.dart' show InformationAccess;

import 'bot_levels.dart';
import 'l10n/app_localizations.dart';
import 'look.dart';
import 'match/texts.dart';
import 'solo.dart';

/// What the player chose on the level screen: the level of each bot seat
/// in the order of [botSeatPlaces], the target points of the match, and
/// the levels of the screen with the limits that the player gave them
/// (E02-REQ-22). Each entry of `levels` is an entry of `offered`.
typedef LevelChoice = ({
  List<BotLevel> levels,
  int targetPoints,
  List<BotLevel> offered,
});

/// The level screen of a new solo match (E02-REQ-07, E02-REQ-08): one card
/// for each bot level, and in each card the 3 bot seats "Left", "Partner"
/// and "Right". A tap on a seat chooses that level for the seat, so each
/// seat is chosen in exactly one card at every time.
///
/// Each card names its level and says how it plays. The screen also says
/// what the bots may see (INV-2): one line for all levels when every level
/// has the seat view, else one line in each card.
///
/// Beside the title the player chooses the target points of the match
/// from [targetPointsChoices] (E02-REQ-20).
///
/// The card of a level with limits ([BotLevel.hasLimits], the 2 search
/// levels) shows the deal limit and the time limit of the level. A tap on
/// one offers [searchDealsChoices] or [searchBudgetChoices] (E02-REQ-22).
///
/// The screen makes no game session. Its route ends with the
/// [LevelChoice] of the player at "Start match". It ends with null at
/// "Back" and at the back button of the phone.
class LevelScreen extends StatefulWidget {
  /// The screen for [levels]. [initial] holds the level of each bot seat at
  /// the start, in the order of [botSeatPlaces]; a level that is not in
  /// [levels] counts as the last level of the list. [targetPoints] are the
  /// target points at the start.
  const LevelScreen({
    super.key,
    required this.levels,
    required this.initial,
    required this.targetPoints,
  }) : assert(initial.length == botSeatPlaces.length);

  /// The levels that the player can choose, one card for each. Not empty.
  final List<BotLevel> levels;

  final List<BotLevel> initial;

  final int targetPoints;

  @override
  State<LevelScreen> createState() => _LevelScreenState();
}

class _LevelScreenState extends State<LevelScreen> {
  /// The levels of the screen, with the limits that the player gave them.
  late final List<BotLevel> _levels = [...widget.levels];

  /// The index in the levels of the screen that each bot seat has, in the
  /// order of [botSeatPlaces].
  late final List<int> _chosen = [
    for (final level in widget.initial)
      widget.levels.contains(level)
          ? widget.levels.indexOf(level)
          : widget.levels.length - 1,
  ];

  late int _targetPoints = widget.targetPoints;

  void _choose(int seatIndex, int levelIndex) {
    if (_chosen[seatIndex] == levelIndex) return;
    setState(() => _chosen[seatIndex] = levelIndex);
  }

  /// Gives the level at [levelIndex] other limits. The seats of the level
  /// stay its seats.
  void _limit(int levelIndex, {int? deals, Duration? budget}) {
    final level = _levels[levelIndex];
    setState(
      () => _levels[levelIndex] = level.withLimits(
        deals: deals ?? level.deals!,
        budget: budget ?? level.budget!,
      ),
    );
  }

  /// Ends the route with the choice of the player. The navigator takes no
  /// second tap in the moment of the first one, so one match starts.
  void _start() => Navigator.of(context).pop<LevelChoice>((
    levels: [for (final index in _chosen) _levels[index]],
    targetPoints: _targetPoints,
    offered: List.unmodifiable(_levels),
  ));

  @override
  Widget build(BuildContext context) {
    final l10n = AppLocalizations.of(context);
    final theme = Theme.of(context);
    final scheme = theme.colorScheme;
    final levels = _levels;
    // One line for all levels, when all of them see the same.
    final allSeatView = levels.every(
      (level) => level.information == InformationAccess.seatView,
    );
    return MediaQuery.withClampedTextScaling(
      maxScaleFactor: 1.15,
      child: Scaffold(
        key: const Key('level-screen'),
        body: Wood(
          child: SafeArea(
            child: Padding(
              padding: const EdgeInsets.fromLTRB(16, 8, 16, 8),
              child: Column(
                crossAxisAlignment: CrossAxisAlignment.stretch,
                children: [
                  Row(
                    children: [
                      Expanded(
                        child: Text(
                          l10n.levelTitle,
                          key: const Key('level-title'),
                          style: theme.textTheme.titleMedium,
                          maxLines: 1,
                          overflow: TextOverflow.ellipsis,
                        ),
                      ),
                      const SizedBox(width: 8),
                      _TargetPoints(
                        points: _targetPoints,
                        onChoose: (points) =>
                            setState(() => _targetPoints = points),
                      ),
                    ],
                  ),
                  const SizedBox(height: 6),
                  Expanded(
                    child: Row(
                      crossAxisAlignment: CrossAxisAlignment.stretch,
                      children: [
                        for (var index = 0; index < levels.length; index++) ...[
                          if (index > 0) const SizedBox(width: 8),
                          Expanded(
                            child: OnPaper(
                              child: _LevelCard(
                                level: levels[index],
                                // The seats that have this level.
                                chosen: [
                                  for (final chosen in _chosen) chosen == index,
                                ],
                                showInformation: !allSeatView,
                                onChoose: (seatIndex) =>
                                    _choose(seatIndex, index),
                                onDeals: (deals) => _limit(index, deals: deals),
                                onBudget: (budget) =>
                                    _limit(index, budget: budget),
                              ),
                            ),
                          ),
                        ],
                      ],
                    ),
                  ),
                  const SizedBox(height: 6),
                  Row(
                    children: [
                      Expanded(
                        child: allSeatView
                            ? Text(
                                l10n.levelAllSeatView,
                                key: const Key('level-information'),
                                style: theme.textTheme.bodySmall?.copyWith(
                                  color: scheme.onSurfaceVariant,
                                ),
                              )
                            : const SizedBox.shrink(),
                      ),
                      // Little room around "Back": on a small phone the line
                      // on the left then fits in one line, also in German.
                      TextButton(
                        key: const Key('level-back'),
                        style: TextButton.styleFrom(
                          padding: const EdgeInsets.symmetric(horizontal: 8),
                        ),
                        onPressed: () => Navigator.of(context).pop(),
                        child: Text(l10n.levelBack),
                      ),
                      const SizedBox(width: 4),
                      FilledButton(
                        key: const Key('level-start'),
                        onPressed: _start,
                        child: Text(l10n.levelStart),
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
}

/// The target points of the new match (E02-REQ-20): the label, the chosen
/// points and an arrow. A tap opens a menu with [targetPointsChoices].
class _TargetPoints extends StatelessWidget {
  const _TargetPoints({required this.points, required this.onChoose});

  final int points;
  final ValueChanged<int> onChoose;

  @override
  Widget build(BuildContext context) {
    final l10n = AppLocalizations.of(context);
    final theme = Theme.of(context);
    final scheme = theme.colorScheme;
    return PopupMenuButton<int>(
      key: const Key('level-target'),
      initialValue: points,
      tooltip: l10n.levelTargetPoints,
      onSelected: onChoose,
      itemBuilder: (context) => [
        for (final choice in targetPointsChoices)
          PopupMenuItem(
            key: Key('level-target-$choice'),
            value: choice,
            height: 36,
            // The menu is outside the screen: it limits the font of the
            // phone itself, as the screen does.
            child: MediaQuery.withClampedTextScaling(
              maxScaleFactor: 1.15,
              child: Text('$choice'),
            ),
          ),
      ],
      child: Padding(
        // With the arrow the row is 32 high: room for a finger.
        padding: const EdgeInsets.only(left: 8, top: 4, bottom: 4),
        child: Row(
          mainAxisSize: MainAxisSize.min,
          children: [
            Text(
              l10n.levelTargetPoints,
              key: const Key('level-target-label'),
              style: theme.textTheme.bodyMedium?.copyWith(
                color: scheme.onSurfaceVariant,
              ),
            ),
            const SizedBox(width: 6),
            Text(
              '$points',
              key: const Key('level-target-value'),
              style: theme.textTheme.titleSmall,
            ),
            Icon(Icons.arrow_drop_down, color: scheme.onSurfaceVariant),
          ],
        ),
      ),
    );
  }
}

/// The card of one level: its name, how it plays, and one row for each bot
/// seat. A card with a chosen seat has the marked look.
class _LevelCard extends StatelessWidget {
  const _LevelCard({
    required this.level,
    required this.chosen,
    required this.showInformation,
    required this.onChoose,
    required this.onDeals,
    required this.onBudget,
  });

  final BotLevel level;

  /// True for each bot seat that has this level, in the order of
  /// [botSeatPlaces].
  final List<bool> chosen;

  /// True when the card says what its level sees.
  final bool showInformation;

  final void Function(int seatIndex) onChoose;

  /// The player chose another deal limit or time limit for the level.
  final ValueChanged<int> onDeals;
  final ValueChanged<Duration> onBudget;

  /// The height of the row of a seat: room for a finger.
  static const double rowHeight = 30;

  @override
  Widget build(BuildContext context) {
    final l10n = AppLocalizations.of(context);
    final theme = Theme.of(context);
    final scheme = theme.colorScheme;
    final marked = chosen.contains(true);
    final name = botLevelName(l10n, level.level, level.botId);
    return Material(
      key: Key('level-${level.level}'),
      color: marked ? scheme.primaryContainer : scheme.surfaceContainerLow,
      clipBehavior: Clip.antiAlias,
      shape: RoundedRectangleBorder(
        borderRadius: BorderRadius.circular(4),
        side: BorderSide(
          color: marked ? scheme.primary : scheme.outlineVariant,
          width: marked ? 2 : 1,
        ),
      ),
      // The texts lie at the top and the seats at the bottom. On a screen
      // that is too low for both, the card scrolls and nothing overflows.
      child: LayoutBuilder(
        builder: (context, constraints) => SingleChildScrollView(
          child: ConstrainedBox(
            constraints: BoxConstraints(minHeight: constraints.maxHeight),
            child: Column(
              mainAxisAlignment: MainAxisAlignment.spaceBetween,
              crossAxisAlignment: CrossAxisAlignment.stretch,
              children: [
                Padding(
                  padding: const EdgeInsets.fromLTRB(10, 8, 10, 4),
                  child: Column(
                    crossAxisAlignment: CrossAxisAlignment.start,
                    children: [
                      Text(
                        name,
                        key: Key('level-${level.level}-name'),
                        style: theme.textTheme.titleSmall,
                      ),
                      const SizedBox(height: 4),
                      Text(
                        level.plays(l10n),
                        key: Key('level-${level.level}-plays'),
                        style: theme.textTheme.bodySmall,
                      ),
                      if (showInformation)
                        Text(
                          informationText(l10n, level.information),
                          key: Key('level-${level.level}-information'),
                          style: theme.textTheme.bodySmall?.copyWith(
                            color: scheme.onSurfaceVariant,
                          ),
                        ),
                    ],
                  ),
                ),
                if (level.hasLimits)
                  Column(
                    crossAxisAlignment: CrossAxisAlignment.stretch,
                    children: [
                      _Limit<int>(
                        id: 'level-${level.level}-deals',
                        label: l10n.levelSearchDeals,
                        menuTitle: l10n.levelSearchDealsMenu,
                        value: level.deals!,
                        choices: searchDealsChoices,
                        text: (deals) => '$deals',
                        name: (deals) => '$deals',
                        onChoose: onDeals,
                      ),
                      _Limit<Duration>(
                        id: 'level-${level.level}-time',
                        label: l10n.levelSearchTime,
                        menuTitle: l10n.levelSearchTimeMenu,
                        value: level.budget!,
                        choices: searchBudgetChoices,
                        text: (budget) => budgetText(l10n, budget),
                        name: (budget) => '${budget.inMilliseconds}',
                        onChoose: onBudget,
                      ),
                    ],
                  ),
                Padding(
                  padding: const EdgeInsets.only(bottom: 4),
                  child: Column(
                    crossAxisAlignment: CrossAxisAlignment.stretch,
                    children: [
                      for (var seat = 0; seat < botSeatPlaces.length; seat++)
                        _SeatRow(
                          key: Key(
                            'level-${level.level}-seat-${botSeatPlaces[seat]}',
                          ),
                          label: seatText(l10n, botSeatPlaces[seat]),
                          semanticsLabel:
                              '$name, ${seatText(l10n, botSeatPlaces[seat])}',
                          chosen: chosen[seat],
                          onTap: () => onChoose(seat),
                        ),
                    ],
                  ),
                ),
              ],
            ),
          ),
        ),
      ),
    );
  }
}

/// One limit of a level in its card (E02-REQ-22): the label, the value
/// and an arrow. A tap opens a menu with [menuTitle] as its first line and
/// then the [choices]. The label is short, so the row fits a card on a
/// small phone; the first line of the menu says that the value is a limit
/// for one move.
///
/// The keys are [id] for the row, `<id>-label`, `<id>-value`, `<id>-title`
/// for the first line of the menu, and `<id>-<name>` for the menu entry of
/// a choice.
class _Limit<T> extends StatelessWidget {
  const _Limit({
    required this.id,
    required this.label,
    required this.menuTitle,
    required this.value,
    required this.choices,
    required this.text,
    required this.name,
    required this.onChoose,
  });

  final String id;
  final String label;
  final String menuTitle;
  final T value;
  final List<T> choices;

  /// A choice as the player reads it.
  final String Function(T choice) text;

  /// A choice in the key of its menu entry.
  final String Function(T choice) name;

  final ValueChanged<T> onChoose;

  /// The height of the row: room for a finger.
  static const double rowHeight = 28;

  @override
  Widget build(BuildContext context) {
    final theme = Theme.of(context);
    final scheme = theme.colorScheme;
    return PopupMenuButton<T>(
      key: Key(id),
      initialValue: value,
      tooltip: menuTitle,
      onSelected: onChoose,
      itemBuilder: (context) => [
        PopupMenuItem(
          enabled: false,
          height: 28,
          child: MediaQuery.withClampedTextScaling(
            maxScaleFactor: 1.15,
            child: Text(
              menuTitle,
              key: Key('$id-title'),
              style: theme.textTheme.labelMedium?.copyWith(
                color: scheme.onSurfaceVariant,
              ),
            ),
          ),
        ),
        for (final choice in choices)
          PopupMenuItem(
            key: Key('$id-${name(choice)}'),
            value: choice,
            height: 36,
            // The menu is outside the screen: it limits the font of the
            // phone itself, as the screen does.
            child: MediaQuery.withClampedTextScaling(
              maxScaleFactor: 1.15,
              child: Text(text(choice)),
            ),
          ),
      ],
      child: SizedBox(
        height: rowHeight,
        child: Padding(
          padding: const EdgeInsets.only(left: 10, right: 4),
          child: Row(
            children: [
              Expanded(
                child: Text(
                  label,
                  key: Key('$id-label'),
                  maxLines: 1,
                  overflow: TextOverflow.ellipsis,
                  style: theme.textTheme.bodySmall?.copyWith(
                    color: scheme.onSurfaceVariant,
                  ),
                ),
              ),
              const SizedBox(width: 4),
              Text(
                text(value),
                key: Key('$id-value'),
                style: theme.textTheme.titleSmall,
              ),
              Icon(
                Icons.arrow_drop_down,
                size: 18,
                color: scheme.onSurfaceVariant,
              ),
            ],
          ),
        ),
      ),
    );
  }
}

/// The row of one bot seat in a level card: a plain row with a radio icon.
class _SeatRow extends StatelessWidget {
  const _SeatRow({
    super.key,
    required this.label,
    required this.semanticsLabel,
    required this.chosen,
    required this.onTap,
  });

  final String label;
  final String semanticsLabel;
  final bool chosen;
  final VoidCallback onTap;

  @override
  Widget build(BuildContext context) {
    final theme = Theme.of(context);
    final scheme = theme.colorScheme;
    return Semantics(
      button: true,
      selected: chosen,
      label: semanticsLabel,
      onTap: onTap,
      excludeSemantics: true,
      child: InkWell(
        onTap: onTap,
        child: SizedBox(
          height: _LevelCard.rowHeight,
          child: Padding(
            padding: const EdgeInsets.symmetric(horizontal: 10),
            child: Row(
              children: [
                Icon(
                  chosen
                      ? Icons.radio_button_checked
                      : Icons.radio_button_unchecked,
                  size: 20,
                  color: chosen ? scheme.primary : scheme.outline,
                ),
                const SizedBox(width: 6),
                Expanded(
                  child: Text(
                    label,
                    maxLines: 1,
                    overflow: TextOverflow.ellipsis,
                    style: chosen
                        ? theme.textTheme.bodyMedium?.copyWith(
                            fontWeight: FontWeight.w700,
                          )
                        : theme.textTheme.bodyMedium?.copyWith(
                            color: scheme.onSurfaceVariant,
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
}
