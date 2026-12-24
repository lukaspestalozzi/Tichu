import 'dart:math' as math;
import 'dart:ui';

import 'card_face.dart';

/// The places on the table of the match screen for one size of the screen
/// (EXPERIENCE.md, section The table). The design is drawn for 800 x 360
/// and for 568 x 320, the smallest phone.
final class TableLayout {
  TableLayout(this.size, {this.question = false, this.notice = false})
    : handCard = (size.height * 0.15).clamp(44.0, 72.0),
      narrow = size.width < 700;

  final Size size;

  /// The Dragon question is open: its buttons and its text need a part of
  /// the room of the pile.
  final bool question;

  /// A line of a Bluetooth table lies above the hand, see [noticeTop]: the
  /// pile needs less room.
  final bool notice;

  /// The width of a card of the hand.
  final double handCard;

  /// True on a small phone.
  final bool narrow;

  /// How far a selected card of the hand stands out.
  static const double raise = 13;

  /// The distance of texts and buttons from the edge of the screen.
  static const double margin = 16;

  static const double buttonHeight = 44;

  /// The room for a seat at the side: its name with its won tricks.
  static const double seatWidth = 98;

  double get handTop => size.height - 7 - CardFace.heightFor(handCard);

  /// The top of the buttons above the hand.
  double get buttonTop => handTop - 62;

  double get seatTop => size.height * (narrow ? 0.25 : 0.29);

  double get playWidth => narrow ? 96 : 112;
  double get passWidth => narrow ? 88 : 104;
  double get passRight => margin + playWidth + (narrow ? 10 : 12);

  /// The room for the pile: under the partner, between the seats at the
  /// sides and above the buttons.
  Rect get pile => Rect.fromLTRB(
    margin + seatWidth,
    36,
    size.width - margin - seatWidth,
    question ? dragonTop - 4 : buttonTop - 4,
  );

  /// The left edge of the points in the trick, between the pile and "Pass".
  /// On a small phone there is no room: they lie above "Tichu".
  double get pointsLeft =>
      narrow ? margin : size.width - passRight - passWidth - 86;

  double get pointsTop => buttonTop + (narrow ? -22 : 12);

  /// Two lines of text between the pile and a card of the hand that stands
  /// out, with the largest font of the phone.
  double get noticeSize => size.height < 360 ? 14 : 16;
  double get noticeHeight => noticeSize * 1.2 * 1.15 * 2 + 1;
  double get noticeTop => handTop - raise - 1 - noticeHeight;

  /// The buttons of the Dragon question: the top, and the distance from the
  /// edge of the screen.
  double get dragonTop => buttonTop - 20;
  double get dragonInset => narrow ? 72 : 130;
  static const double dragonWidth = 112;

  /// Half the width of the partner.
  double get partnerHalf => narrow ? 117 : 160;

  /// The room for the beaten plays of the player, between the place of
  /// "Tichu" and the points or "Pass".
  Rect get ownPlays => question
      ? Rect.fromLTRB(
          dragonInset + dragonWidth + 6,
          36,
          size.width - dragonInset - dragonWidth - 6,
          notice ? noticeTop - 2 : handTop - 38,
        )
      : Rect.fromLTRB(
          pile.left + 4,
          36,
          narrow ? size.width - passRight - passWidth - 8 : pointsLeft - 6,
          notice ? noticeTop - 2 : handTop - 20,
        );

  /// The scale of the pile when the room is no limit: 1 at 800 x 360.
  double get pileScale =>
      math.min((ownPlays.bottom - 4 - 36) / 214, (size.width - 228) / 330);

  /// The middle of the pile.
  Offset get pileCentre => Offset(size.width / 2, 36 + 104 * pileScale);
}
