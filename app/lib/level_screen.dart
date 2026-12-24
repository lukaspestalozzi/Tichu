import 'package:material_ui/material_ui.dart';
import 'package:tichu_bots/tichu_bots.dart' show InformationAccess;

import 'bot_levels.dart';
import 'l10n/app_localizations.dart';
import 'look.dart';
import 'match/styles.dart';
import 'match/table_layout.dart';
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

/// The level screen of a new solo match (E02-REQ-07, E05-REQ-44): one table
/// on paper. The bot levels are its rows, and the 3 bot seats "Left",
/// "Partner" and "Right" are its columns. A tap where a row and a column
/// meet chooses that level for that seat, so each column always has
/// exactly one chosen level.
///
/// Each row names its level and says how it plays (E02-REQ-08). The screen
/// also says what the bots may see (INV-2): one line for all levels when
/// every level has the seat view, else one line in each row.
///
/// Beside the title the player chooses the target points of the match
/// from [targetPointsChoices] (E02-REQ-20).
///
/// The row of a level with limits ([BotLevel.hasLimits], the 2 search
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

  /// The levels that the player can choose, one row for each. Not empty.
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
                          style: theme.textTheme.titleLarge,
                          maxLines: 1,
                          overflow: TextOverflow.ellipsis,
                        ),
                      ),
                      const SizedBox(width: 8),
                      _Choice<int>(
                        id: 'level-target',
                        label: l10n.levelTargetPoints,
                        tooltip: l10n.levelTargetPoints,
                        value: _targetPoints,
                        choices: targetPointsChoices,
                        text: (points) => '$points',
                        name: (points) => '$points',
                        onChoose: (points) =>
                            setState(() => _targetPoints = points),
                      ),
                    ],
                  ),
                  const SizedBox(height: 6),
                  Expanded(
                    child: OnPaper(
                      child: _LevelTable(
                        levels: levels,
                        chosen: _chosen,
                        showInformation: !allSeatView,
                        onChoose: _choose,
                        onDeals: (index, deals) => _limit(index, deals: deals),
                        onBudget: (index, budget) =>
                            _limit(index, budget: budget),
                      ),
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
                                style: theme.textTheme.bodyMedium,
                              )
                            : const SizedBox.shrink(),
                      ),
                      SizedBox(
                        height: TableLayout.buttonHeight,
                        child: OutlinedButton(
                          key: const Key('level-back'),
                          onPressed: () => Navigator.of(context).pop(),
                          child: Text(l10n.levelBack),
                        ),
                      ),
                      const SizedBox(width: 12),
                      SizedBox(
                        height: TableLayout.buttonHeight,
                        child: FilledButton(
                          key: const Key('level-start'),
                          onPressed: _start,
                          child: Text(l10n.levelStart),
                        ),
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

/// The table of the levels: one row for each of [levels], one column for
/// each bot seat, and a column for the limits of a level.
class _LevelTable extends StatelessWidget {
  const _LevelTable({
    required this.levels,
    required this.chosen,
    required this.showInformation,
    required this.onChoose,
    required this.onDeals,
    required this.onBudget,
  });

  final List<BotLevel> levels;

  /// The index in [levels] of each bot seat, in the order of
  /// [botSeatPlaces].
  final List<int> chosen;

  /// True when each row says what its level sees.
  final bool showInformation;

  final void Function(int seatIndex, int levelIndex) onChoose;

  /// The player chose another deal limit or time limit for a level.
  final void Function(int levelIndex, int deals) onDeals;
  final void Function(int levelIndex, Duration budget) onBudget;

  static const double _headHeight = 26;

  /// The height of a row: room for a finger, and no more than looks like
  /// a table on a large screen.
  static const double _minRow = 42;
  static const double _maxRow = 60;

  @override
  Widget build(BuildContext context) {
    final l10n = AppLocalizations.of(context);
    final theme = Theme.of(context).textTheme;
    final narrow = MediaQuery.sizeOf(context).width < 700;
    final small = narrow ? sheetText.copyWith(fontSize: 14) : sheetText;
    Widget row({
      Key? key,
      required Widget level,
      required Widget limits,
      required Widget Function(int seatIndex) seat,
    }) => Row(
      key: key,
      children: [
        SizedBox(width: narrow ? 222 : 260, child: level),
        SizedBox(width: narrow ? 112 : 150, child: limits),
        for (var index = 0; index < botSeatPlaces.length; index++)
          Expanded(child: seat(index)),
      ],
    );

    return Align(
      alignment: Alignment.topCenter,
      child: DecoratedBox(
        decoration: sheetDecoration,
        child: Padding(
          padding: const EdgeInsets.fromLTRB(16, 4, 8, 4),
          child: Material(
            type: MaterialType.transparency,
            child: LayoutBuilder(
              builder: (context, constraints) {
                final height =
                    ((constraints.maxHeight - _headHeight) / levels.length)
                        .clamp(_minRow, _maxRow);
                return SingleChildScrollView(
                  child: Column(
                    crossAxisAlignment: CrossAxisAlignment.stretch,
                    children: [
                      SizedBox(
                        height: _headHeight,
                        child: row(
                          level: const SizedBox.shrink(),
                          limits: levels.any((level) => level.hasLimits)
                              ? Text(
                                  l10n.levelLimits,
                                  key: const Key('level-limits'),
                                  style: small,
                                )
                              : const SizedBox.shrink(),
                          // Each choice says its seat to a screen reader.
                          seat: (index) => ExcludeSemantics(
                            child: Text(
                              seatText(l10n, botSeatPlaces[index]),
                              key: Key('level-seat-${botSeatPlaces[index]}'),
                              style: theme.titleSmall,
                              textAlign: TextAlign.center,
                              maxLines: 1,
                            ),
                          ),
                        ),
                      ),
                      for (final (index, level) in levels.indexed)
                        DecoratedBox(
                          decoration: const BoxDecoration(
                            border: Border(top: BorderSide(color: Look.line)),
                          ),
                          child: ConstrainedBox(
                            constraints: BoxConstraints(minHeight: height),
                            child: row(
                              key: Key('level-${level.level}'),
                              level: _name(
                                l10n,
                                theme.titleSmall,
                                small,
                                level,
                              ),
                              limits: level.hasLimits
                                  ? _limits(l10n, index, level)
                                  : const SizedBox.shrink(),
                              seat: (seatIndex) => _SeatChoice(
                                key: Key(
                                  'level-${level.level}-seat-'
                                  '${botSeatPlaces[seatIndex]}',
                                ),
                                height: height,
                                semanticsLabel:
                                    '${_nameOf(l10n, level)}, '
                                    '${seatText(l10n, botSeatPlaces[seatIndex])}',
                                chosen: chosen[seatIndex] == index,
                                onTap: () => onChoose(seatIndex, index),
                              ),
                            ),
                          ),
                        ),
                    ],
                  ),
                );
              },
            ),
          ),
        ),
      ),
    );
  }

  String _nameOf(AppLocalizations l10n, BotLevel level) =>
      botLevelName(l10n, level.level, level.botId);

  Widget _name(
    AppLocalizations l10n,
    TextStyle? name,
    TextStyle small,
    BotLevel level,
  ) => Column(
    crossAxisAlignment: CrossAxisAlignment.start,
    children: [
      Text(
        _nameOf(l10n, level),
        key: Key('level-${level.level}-name'),
        style: name,
      ),
      // One line, also with a large font of the phone: a second line would
      // push the last row off a small phone.
      FittedBox(
        fit: BoxFit.scaleDown,
        child: Text(
          level.plays(l10n),
          key: Key('level-${level.level}-plays'),
          style: small,
        ),
      ),
      if (showInformation)
        Text(
          informationText(l10n, level.information),
          key: Key('level-${level.level}-information'),
          style: small,
        ),
    ],
  );

  /// The 2 limits of a level (E02-REQ-22). The head of the table names
  /// them, and the first line of each menu says that the value is a limit
  /// for one move.
  Widget _limits(AppLocalizations l10n, int index, BotLevel level) => Row(
    children: [
      Expanded(
        child: _Choice<int>(
          id: 'level-${level.level}-deals',
          tooltip: '${_nameOf(l10n, level)}, ${l10n.levelSearchDealsMenu}',
          menuTitle: l10n.levelSearchDealsMenu,
          value: level.deals!,
          choices: searchDealsChoices,
          text: (deals) => '$deals',
          name: (deals) => '$deals',
          onChoose: (deals) => onDeals(index, deals),
        ),
      ),
      Expanded(
        child: _Choice<Duration>(
          id: 'level-${level.level}-time',
          tooltip: '${_nameOf(l10n, level)}, ${l10n.levelSearchTimeMenu}',
          menuTitle: l10n.levelSearchTimeMenu,
          value: level.budget!,
          choices: searchBudgetChoices,
          text: (budget) => budgetText(l10n, budget),
          name: (budget) => '${budget.inMilliseconds}',
          onChoose: (budget) => onBudget(index, budget),
        ),
      ),
    ],
  );
}

/// A value with an arrow, after its [label] if it has one. A screen reader
/// hears [tooltip] with the value. A tap opens a
/// menu with [menuTitle] as its first line, if it has one, and then the
/// [choices]; the present value has a tick.
///
/// The keys are [id] for the whole, `<id>-label`, `<id>-value`,
/// `<id>-title` for the first line of the menu, and `<id>-<name>` for the
/// menu entry of a choice.
class _Choice<T> extends StatelessWidget {
  const _Choice({
    required this.id,
    this.label,
    required this.tooltip,
    this.menuTitle,
    required this.value,
    required this.choices,
    required this.text,
    required this.name,
    required this.onChoose,
  });

  final String id;
  final String? label;
  final String tooltip;
  final String? menuTitle;
  final T value;
  final List<T> choices;

  /// A choice as the player reads it.
  final String Function(T choice) text;

  /// A choice in the key of its menu entry.
  final String Function(T choice) name;

  final ValueChanged<T> onChoose;

  /// Room for a finger.
  static const double height = 36;

  @override
  Widget build(BuildContext context) {
    final theme = Theme.of(context).textTheme;
    // The menu is outside the screen: it limits the font of the phone
    // itself, as the screen does.
    Widget entry(Widget child) =>
        MediaQuery.withClampedTextScaling(maxScaleFactor: 1.15, child: child);
    return PopupMenuButton<T>(
      key: Key(id),
      tooltip: tooltip,
      onSelected: onChoose,
      itemBuilder: (context) => [
        if (menuTitle case final title?)
          PopupMenuItem(
            enabled: false,
            height: 28,
            child: entry(
              Text(
                title,
                key: Key('$id-title'),
                style: sheetText.copyWith(fontSize: 14, color: Look.ink),
              ),
            ),
          ),
        for (final choice in choices)
          PopupMenuItem(
            key: Key('$id-${name(choice)}'),
            value: choice,
            height: 36,
            child: entry(
              Semantics(
                selected: choice == value,
                child: Row(
                  children: [
                    Expanded(child: Text(text(choice))),
                    if (choice == value)
                      const Icon(Icons.check, size: 20, color: Look.ink),
                  ],
                ),
              ),
            ),
          ),
      ],
      child: SizedBox(
        height: height,
        child: FittedBox(
          fit: BoxFit.scaleDown,
          alignment: Alignment.centerLeft,
          child: Row(
            mainAxisSize: MainAxisSize.min,
            children: [
              if (label case final label?) ...[
                Text(label, key: Key('$id-label'), style: theme.bodyLarge),
                const SizedBox(width: 6),
              ],
              Text(text(value), key: Key('$id-value'), style: theme.titleSmall),
              const Icon(Icons.arrow_drop_down, size: 20),
            ],
          ),
        ),
      ),
    );
  }
}

/// The place where the row of a level and the column of a seat meet.
class _SeatChoice extends StatelessWidget {
  const _SeatChoice({
    super.key,
    required this.height,
    required this.semanticsLabel,
    required this.chosen,
    required this.onTap,
  });

  final double height;
  final String semanticsLabel;
  final bool chosen;
  final VoidCallback onTap;

  @override
  Widget build(BuildContext context) => Semantics(
    button: true,
    selected: chosen,
    label: semanticsLabel,
    onTap: onTap,
    excludeSemantics: true,
    child: InkWell(
      onTap: onTap,
      child: SizedBox(
        height: height,
        child: Icon(
          chosen ? Icons.radio_button_checked : Icons.radio_button_unchecked,
          size: 24,
          color: chosen ? Look.ochreDark : Look.edgeDark,
        ),
      ),
    ),
  );
}
