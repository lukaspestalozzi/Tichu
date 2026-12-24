import 'package:material_ui/material_ui.dart';

import '../look.dart';

/// The smallest size of a text on the phone of [context], as the design has
/// it: 16 on a phone 360 high, and 14 on a lower one.
double smallestText(BuildContext context) =>
    MediaQuery.sizeOf(context).height < 360 ? 14 : 16;

/// The texts on the sheets: the results, the tricks and the bot report.
const TextStyle smallText = TextStyle(fontSize: 13, height: 1.2);
const TextStyle strongText = TextStyle(
  fontSize: 15,
  height: 1.2,
  fontWeight: FontWeight.w700,
);

/// A row of a table on a sheet, and the row of the total.
const TextStyle sheetText = TextStyle(fontSize: 16, height: 1.2);
const TextStyle totalText = TextStyle(
  fontSize: 19,
  height: 1.2,
  fontWeight: FontWeight.w700,
);

/// What else a result says.
const TextStyle resultText = TextStyle(fontSize: 15, height: 1.25);

/// A short text on the table, for example "passes".
const TextStyle tableText = TextStyle(fontSize: 16, height: 1.25);

/// The name of a seat.
const TextStyle nameStyle = TextStyle(
  fontSize: 18,
  height: 1.15,
  fontWeight: FontWeight.w700,
);

/// The score at the top left.
const TextStyle scoreStyle = TextStyle(
  fontSize: 21,
  height: 1.15,
  fontWeight: FontWeight.w700,
);

/// A call at a seat.
const TextStyle callStyle = TextStyle(
  fontFamily: Look.brush,
  fontSize: 18,
  height: 1.15,
  fontWeight: FontWeight.w400,
);

/// What the table says to the player, on the wood.
const TextStyle messageStyle = TextStyle(
  fontSize: 19,
  height: 1.15,
  fontWeight: FontWeight.w700,
);
