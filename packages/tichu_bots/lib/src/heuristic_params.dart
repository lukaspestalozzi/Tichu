/// The numbers of the rules of the heuristic bot: every value that is a
/// judgment and not a rule of the game.
///
/// A hand is measured in "tricks to give away": each combination costs
/// [groupCost], and a combination that wins a trick with the chance s gives
/// 2 * s back.
///
/// The default constructor holds the values that the heuristic bot plays
/// with. Another set of values makes another bot: the tuner
/// (`tool/tune.dart`) looks for a better set by self-play.
final class HeuristicParams {
  const HeuristicParams({
    this.grandTichuLimit = 5.5,
    this.grandDragon = 3,
    this.grandPhoenix = 2.5,
    this.grandBomb = 3,
    this.grandAce = 1.5,
    this.grandKing = 0.5,
    this.tichuLimit = -0.4,
    this.earlyTichuLimit = -1.2,
    this.contestedTichuLimit = -1.2,
    this.tichuFewestCards = 10,
    this.groupCost = 1.1,
    this.bombValue = 1.6,
    this.dogCost = 0.6,
    this.winner = 0.85,
    this.singleOdds = 0.55,
    this.pairOdds2 = 0.78,
    this.pairOdds3 = 0.55,
    this.pairOdds4 = 0.4,
    this.tripleOdds3 = 0.93,
    this.tripleOdds4 = 0.78,
    this.phoenixPairOdds = 0.9,
    this.phoenixStrength = 0.95,
    this.phoenixUnderDragon = 0.6,
    this.straight5 = 0.5,
    this.straight5Rank = 0.03,
    this.straight6 = 0.7,
    this.straight6Rank = 0.02,
    this.longStraight = 0.9,
    this.pairSequence2 = 0.45,
    this.pairSequence2Rank = 0.03,
    this.longPairSequence = 0.9,
    this.fullHousePair = 0.35,
    this.fullHousePairLimit = 0.4,
    this.exchangeRankCost = 0.07,
    this.exchangeKeepMargin = 1,
    this.leadRankWeight = 0.01,
    this.nearEndWorth = 0.5,
    this.callWorth = 0.5,
    this.pointWorth = 0.02,
    this.passMargin = 0.15,
    this.passWorth = 0.5,
    this.dragonPointCost = 0.04,
    this.bombPoints = 20,
    this.bombOwnerCards = 2,
    this.bombCalledCards = 7,
  });

  /// The parameters with [values] in the order of [names].
  factory HeuristicParams.fromValues(List<double> values) {
    if (values.length != names.length) {
      throw ArgumentError.value(values.length, 'values.length');
    }
    var i = 0;
    return HeuristicParams(
      grandTichuLimit: values[i++],
      grandDragon: values[i++],
      grandPhoenix: values[i++],
      grandBomb: values[i++],
      grandAce: values[i++],
      grandKing: values[i++],
      tichuLimit: values[i++],
      earlyTichuLimit: values[i++],
      contestedTichuLimit: values[i++],
      tichuFewestCards: values[i++],
      groupCost: values[i++],
      bombValue: values[i++],
      dogCost: values[i++],
      winner: values[i++],
      singleOdds: values[i++],
      pairOdds2: values[i++],
      pairOdds3: values[i++],
      pairOdds4: values[i++],
      tripleOdds3: values[i++],
      tripleOdds4: values[i++],
      phoenixPairOdds: values[i++],
      phoenixStrength: values[i++],
      phoenixUnderDragon: values[i++],
      straight5: values[i++],
      straight5Rank: values[i++],
      straight6: values[i++],
      straight6Rank: values[i++],
      longStraight: values[i++],
      pairSequence2: values[i++],
      pairSequence2Rank: values[i++],
      longPairSequence: values[i++],
      fullHousePair: values[i++],
      fullHousePairLimit: values[i++],
      exchangeRankCost: values[i++],
      exchangeKeepMargin: values[i++],
      leadRankWeight: values[i++],
      nearEndWorth: values[i++],
      callWorth: values[i++],
      pointWorth: values[i++],
      passMargin: values[i++],
      passWorth: values[i++],
      dragonPointCost: values[i++],
      bombPoints: values[i++],
      bombOwnerCards: values[i++],
      bombCalledCards: values[i++],
    );
  }

  /// The values that the tuner (`tool/tune.dart`) found in 83 minutes of
  /// self-play, rounded to 3 digits. Not the default: the heuristic bot
  /// plays with them only when a caller asks so.
  static const HeuristicParams tuned = HeuristicParams(
    grandTichuLimit: 5,
    tichuLimit: 0.053,
    tichuFewestCards: 12,
    bombValue: 2.244,
    pairOdds3: 0.634,
    tripleOdds3: 0.844,
    phoenixUnderDragon: 0.66,
    straight5: 0.418,
    straight5Rank: 0,
    straight6: 0.75,
    straight6Rank: 0.03,
    longStraight: 1,
    pairSequence2Rank: 0.012,
    fullHousePair: 0.293,
    fullHousePairLimit: 0.854,
    exchangeRankCost: 0.13,
    leadRankWeight: 0.03,
    nearEndWorth: 0.443,
    pointWorth: 0.03,
    passMargin: 0.2,
    passWorth: 0.6,
    dragonPointCost: 0.063,
    bombPoints: 49,
    bombOwnerCards: 5,
    bombCalledCards: 5,
  );

  /// The names of the parameters, in the order of [values].
  static const List<String> names = [
    'grandTichuLimit',
    'grandDragon',
    'grandPhoenix',
    'grandBomb',
    'grandAce',
    'grandKing',
    'tichuLimit',
    'earlyTichuLimit',
    'contestedTichuLimit',
    'tichuFewestCards',
    'groupCost',
    'bombValue',
    'dogCost',
    'winner',
    'singleOdds',
    'pairOdds2',
    'pairOdds3',
    'pairOdds4',
    'tripleOdds3',
    'tripleOdds4',
    'phoenixPairOdds',
    'phoenixStrength',
    'phoenixUnderDragon',
    'straight5',
    'straight5Rank',
    'straight6',
    'straight6Rank',
    'longStraight',
    'pairSequence2',
    'pairSequence2Rank',
    'longPairSequence',
    'fullHousePair',
    'fullHousePairLimit',
    'exchangeRankCost',
    'exchangeKeepMargin',
    'leadRankWeight',
    'nearEndWorth',
    'callWorth',
    'pointWorth',
    'passMargin',
    'passWorth',
    'dragonPointCost',
    'bombPoints',
    'bombOwnerCards',
    'bombCalledCards',
  ];

  // Grand Tichu: the first 8 cards are worth points, and the bot calls from
  // a limit.

  /// The 8-card score from which the bot calls Grand Tichu.
  final double grandTichuLimit;

  /// What the Dragon adds to the 8-card score.
  final double grandDragon;

  /// What the Phoenix adds to the 8-card score.
  final double grandPhoenix;

  /// What 4 cards of one rank add to the 8-card score.
  final double grandBomb;

  /// What an Ace adds to the 8-card score.
  final double grandAce;

  /// What a King adds to the 8-card score.
  final double grandKing;

  // Tichu

  /// The bot calls Tichu when the cost of its 14 cards is at most this.
  final double tichuLimit;

  /// The same before the exchange, where 3 cards of the hand still change.
  final double earlyTichuLimit;

  /// The same after the exchange when an opponent has called.
  final double contestedTichuLimit;

  /// The bot calls no Tichu when another seat holds fewer cards than this:
  /// a seat that has played many cards is ahead.
  final double tichuFewestCards;

  // The cost of a hand

  /// What one combination in a hand costs before its chance to win.
  final double groupCost;

  /// What a bomb in a hand is worth.
  final double bombValue;

  /// What the Dog in a hand costs: it needs a lead and wins nothing.
  final double dogCost;

  /// A combination with at least this chance to win counts as a winner.
  final double winner;

  /// The chance that no opponent beats a single card is this value to the
  /// power of n, with n the cards that are higher and not seen yet.
  final double singleOdds;

  /// The chance that no opponent holds a higher pair of a rank of which 2
  /// cards are not seen yet.
  final double pairOdds2;

  /// The same with 3 cards of the rank not seen yet.
  final double pairOdds3;

  /// The same with all 4 cards of the rank not seen yet.
  final double pairOdds4;

  /// The chance that no opponent holds a higher triple of a rank of which
  /// 3 cards are not seen yet.
  final double tripleOdds3;

  /// The same with all 4 cards of the rank not seen yet.
  final double tripleOdds4;

  /// What the chance of every pair is multiplied with while the Phoenix is
  /// in the hand of another seat.
  final double phoenixPairOdds;

  /// The chance that the Phoenix as a single wins a trick when no other
  /// seat holds the Dragon.
  final double phoenixStrength;

  /// The same while another seat holds the Dragon.
  final double phoenixUnderDragon;

  /// The chance that a straight of 5 cards with the highest rank 5 wins.
  final double straight5;

  /// What each rank above 5 adds to [straight5].
  final double straight5Rank;

  /// The chance that a straight of 6 cards with the highest rank 6 wins.
  final double straight6;

  /// What each rank above 6 adds to [straight6].
  final double straight6Rank;

  /// The chance that a straight of 7 or more cards wins.
  final double longStraight;

  /// The chance that a sequence of 2 pairs with the highest rank 3 wins.
  final double pairSequence2;

  /// What each rank above 3 adds to [pairSequence2].
  final double pairSequence2Rank;

  /// The chance that a sequence of 3 or more pairs wins.
  final double longPairSequence;

  /// The part of the chance to lose with a triple that the pair of a full
  /// house takes away.
  final double fullHousePair;

  /// A triple takes a pair for a full house when the pair alone wins with
  /// less than this chance.
  final double fullHousePairLimit;

  // The exchange

  /// What each rank of a card adds to the cost to give it to an opponent:
  /// a high card also helps the seat that gets it.
  final double exchangeRankCost;

  /// A hand whose cost is at most [tichuLimit] plus this keeps its high
  /// cards and gives its weakest card to the partner.
  final double exchangeKeepMargin;

  // The lead

  /// The order of the combinations that lose: 10 times the chance to win
  /// plus this value for each rank. The lowest comes first.
  final double leadRankWeight;

  // The answer

  /// What a trick is worth more for each card that the opponent with the
  /// fewest cards holds less than 4.
  final double nearEndWorth;

  /// What a trick is worth more when its owner has called and no seat has
  /// finished.
  final double callWorth;

  /// What a trick is worth more for each point on the table.
  final double pointWorth;

  /// A play must leave a hand that is better than the hand after a pass by
  /// this much.
  final double passMargin;

  /// What each unit of the worth of a trick above 1 adds to [passMargin].
  final double passWorth;

  /// What each point on the table costs a play of the Dragon: the trick
  /// goes to an opponent with its points.
  final double dragonPointCost;

  // Bombs

  /// The bot bombs a trick with at least this many points.
  final double bombPoints;

  /// The bot bombs the play of an opponent that holds at most this many
  /// cards.
  final double bombOwnerCards;

  /// The bot bombs the play of an opponent that has called and holds at
  /// most this many cards.
  final double bombCalledCards;

  /// The values of the parameters, in the order of [names].
  List<double> get values => [
    grandTichuLimit,
    grandDragon,
    grandPhoenix,
    grandBomb,
    grandAce,
    grandKing,
    tichuLimit,
    earlyTichuLimit,
    contestedTichuLimit,
    tichuFewestCards,
    groupCost,
    bombValue,
    dogCost,
    winner,
    singleOdds,
    pairOdds2,
    pairOdds3,
    pairOdds4,
    tripleOdds3,
    tripleOdds4,
    phoenixPairOdds,
    phoenixStrength,
    phoenixUnderDragon,
    straight5,
    straight5Rank,
    straight6,
    straight6Rank,
    longStraight,
    pairSequence2,
    pairSequence2Rank,
    longPairSequence,
    fullHousePair,
    fullHousePairLimit,
    exchangeRankCost,
    exchangeKeepMargin,
    leadRankWeight,
    nearEndWorth,
    callWorth,
    pointWorth,
    passMargin,
    passWorth,
    dragonPointCost,
    bombPoints,
    bombOwnerCards,
    bombCalledCards,
  ];
}
