import 'package:material_ui/material_ui.dart';

import '../look.dart';
import 'styles.dart';
import 'texts.dart';

/// One row of a [PointsTable]. [id] names it in the keys of its numbers.
typedef PointsRow = ({String id, String label, int own, int other});

/// The points of both teams on paper, the own team first: thin lines
/// between the rows and a thick line above the total. The results and the
/// scores of the rounds use it.
class PointsTable extends StatelessWidget {
  const PointsTable({
    super.key,
    required this.teams,
    this.head = false,
    this.rows = const [],
    this.total,
    this.notes,
    this.totalNote,
  });

  /// The names of the 2 teams, the own one first. A screen reader hears them
  /// with each number.
  final (String, String) teams;

  /// Shows the [teams] in the first row.
  final bool head;
  final List<PointsRow> rows;
  final PointsRow? total;

  /// One more column at the right with a text for each of the [rows], and
  /// [totalNote] for the [total].
  final List<String>? notes;
  final Widget? totalNote;

  @override
  Widget build(BuildContext context) {
    final withNotes = notes != null || totalNote != null;
    TableRow row(
      Widget label,
      Widget own,
      Widget other,
      Widget? note, {
      double line = 0,
    }) {
      Widget cell(Widget child, {double left = 0}) =>
          Padding(padding: EdgeInsets.fromLTRB(left, 3, 0, 3), child: child);
      return TableRow(
        decoration: BoxDecoration(
          border: line == 0
              ? null
              : Border(
                  top: BorderSide(
                    color: line > 1 ? Look.ink : Look.line,
                    width: line,
                  ),
                ),
        ),
        children: [
          cell(label),
          cell(own),
          cell(other),
          if (withNotes) cell(note ?? const SizedBox.shrink(), left: 18),
        ],
      );
    }

    TableRow points(
      PointsRow each,
      TextStyle style,
      Widget? note,
      double line,
    ) {
      Widget number(String side, String team, int value) => Text(
        pointsText(value),
        semanticsLabel: '$team $value',
        key: Key('${each.id}-$side'),
        style: style,
        textAlign: TextAlign.end,
      );
      return row(
        Text(each.label, style: style),
        number('own', teams.$1, each.own),
        number('other', teams.$2, each.other),
        note,
        line: line,
      );
    }

    return Table(
      defaultVerticalAlignment: TableCellVerticalAlignment.middle,
      columnWidths: {
        0: const FlexColumnWidth(1.3),
        1: const FlexColumnWidth(1.1),
        2: const FlexColumnWidth(1.1),
        if (withNotes) 3: const FlexColumnWidth(1.9),
      },
      children: [
        if (head)
          row(
            const SizedBox.shrink(),
            Text(teams.$1, style: sheetText, textAlign: TextAlign.end),
            Text(teams.$2, style: sheetText, textAlign: TextAlign.end),
            null,
          ),
        for (final (index, each) in rows.indexed)
          points(
            each,
            sheetText,
            notes == null ? null : Text(notes![index], style: smallText),
            1,
          ),
        if (total case final total?) points(total, totalText, totalNote, 2.4),
      ],
    );
  }
}
