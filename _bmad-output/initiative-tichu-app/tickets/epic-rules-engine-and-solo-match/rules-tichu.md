# Tichu rules for the rules engine

This file is the rule reference for E01. It restates the standard rules of the card game in short form. On 2026-12-22 it was compared with the rules and the FAQ of the publisher, Fata Morgana Spiele in Bern. The section "Edge cases" says for each disputed point what the publisher states and what the publisher leaves open.

## Sources

Read on 2026-12-22:

- English rules, page: https://fatamorgana.ch/fatamorgana/tichu/english-rules
- English rules, PDF: https://fatamorgana.ch/media/pages/fatamorgana/tichu/english-rules/ee9126a1b5-1703236359/tichu_e.pdf
- German rules, PDF: https://fatamorgana.ch/media/pages/fatamorgana/tichu/350c249415-1652447731/ti_regel21blech.pdf
- German FAQ of the publisher: https://fatamorgana.ch/fatamorgana/tichu/faq

Where the rules and the FAQ say nothing, Q decided the rule on 2026-12-22. The section "Edge cases" lists those rules.

## Cards

- 56 cards: 52 suit cards and 4 special cards.
- Suit cards: 4 suits (Jade, Sword, Pagoda, Star), each with the ranks 2 to 10, Jack (11), Queen (12), King (13), Ace (14).
- Special cards: Mah Jong, Dog, Phoenix, Dragon.

## Seats and play order

- 4 seats with the numbers 0 to 3. Play order is 0, 1, 2, 3, 0.
- At a real table play goes to the right ("Play continues to the right."). So seat 1 sits to the right of seat 0.
- Seats 0 and 2 form one team. Seats 1 and 3 form the other team.

## Sequence of a round

1. The engine deals 8 cards to each seat.
2. Each seat calls Grand Tichu or declines. The seats decide in any order.
3. The engine deals 6 more cards to each seat.
4. Each seat gives 3 cards face down: one to each other seat. All seats choose before any seat receives a card.
5. The seat that holds the Mah Jong leads the first trick.
6. Seats play tricks until the round ends.
7. The engine scores the round.

## Tricks

- The seat that leads plays any combination. A seat that leads cannot pass.
- Each next seat in play order plays a higher combination or passes. A seat that passed may play again later in the same trick.
- A trick ends when all other seats that still hold cards have passed in a row. The seat that played last wins the trick and leads the next trick.
- A seat with no cards has finished. Play skips a finished seat.
- If the winner of a trick has finished, the next seat in play order that holds cards leads.

## Combinations

| Combination | Cards | Rank of the combination |
|-------------|-------|-------------------------|
| Single | 1 card | The rank of the card |
| Pair | 2 cards of the same rank | The rank |
| Triple | 3 cards of the same rank | The rank |
| Full house | A triple and a pair | The rank of the triple |
| Straight | 5 or more cards with consecutive ranks | The highest rank |
| Pair sequence | 2 or more pairs with consecutive ranks | The highest rank |
| Bomb: four of a kind | 4 cards of the same rank | The rank |
| Bomb: straight flush | 5 or more consecutive cards of one suit | Length first, then the highest rank |

- A combination beats another combination of the same type and the same number of cards with a higher rank.
- A bomb beats every combination that is not a bomb.
- A straight flush beats every four of a kind. A longer straight flush beats a shorter one. Between straight flushes of the same length, the higher rank wins.
- An Ace is always high. A straight does not go round the corner.

## Bombs

- A seat that holds cards may play a bomb at any time while a trick is open, also when the seat is not at turn.
- A seat may also lead a bomb.
- After a bomb, the turn passes to the next seat in play order after the seat that played the bomb.
- No bomb can be played on the Dog.

## Mah Jong

- The Mah Jong has rank 1. It is the lowest single and may start a straight (1, 2, 3, 4, 5).
- The seat that plays the Mah Jong may wish for one rank from 2 to Ace. The wish is optional.
- While a wish is open, a seat at turn that holds a suit card of the wished rank and can play it in a legal combination must play such a combination.
- The wish starts after the play that holds the Mah Jong. A card of the wished rank in that same play does not end the wish.
- The wish ends when a later play holds a card of the wished rank.
- The Phoenix cannot fulfil a wish.

## Dog

- The Dog can only be led, as a single card.
- The trick ends at once. The partner of the seat that played the Dog leads the next trick.
- If the partner has finished, the next seat in play order after the partner that holds cards leads.
- The Dog has no rank and scores 0 points.

## Phoenix

- The Phoenix stands for any rank from 2 to Ace in a pair, a triple, a full house, a straight or a pair sequence.
- Where the Phoenix can stand for 2 ranks, the player names the rank. If the player names none, the higher reading counts (FAQ: "gilt die höhere Variante"). 2 card sets have 2 readings:
  - A full house of 2 pairs and the Phoenix: either pair can become the triple.
  - A straight with no gap: the Phoenix is the top card or the bottom card. It cannot stand above the Ace or below the 2.
- 4 cards of the same rank and the Phoenix are not a full house.
- The Phoenix cannot be part of a bomb.
- As a single card the Phoenix beats every single card except the Dragon. Its rank is half a rank above the card under it.
- A Phoenix that is led as a single has the rank 1.5.
- The Phoenix scores minus 25 points.

## Dragon

- The Dragon can only be played as a single card. It is the highest single.
- The seat that wins a trick with the Dragon gives the whole trick to one seat of the other team. The winner chooses the seat.
- A bomb beats the Dragon. The seat that played the bomb then wins the trick and keeps it.
- The Dragon scores 25 points.

## Tichu calls

- Grand Tichu: a seat may call it after its first 8 cards and before it sees more cards. It scores plus 200 or minus 200.
- Tichu: a seat that holds all 14 cards may call it before it plays its first card of the round. It scores plus 100 or minus 100.
- No seat may call Tichu while some seats have given their 3 exchange cards and other seats have not (FAQ). A call is legal before the first seat gives its cards and again when all 4 seats have given them.
- A seat that called Grand Tichu cannot call Tichu (Q's decision, see the edge cases).
- A call succeeds when the seat finishes first in the round. Otherwise the call fails.
- The team scores the call in addition to the card points, also after a double victory.

## End of a round

- The round ends when only one seat holds cards.
- The round also ends at once when both seats of a team finish first and second (double victory).
- When the round ends, the open trick goes to the seat that played last in it.

## Scoring of a round

- Card points: each King 10, each Ten 10, each Five 5, the Dragon 25, the Phoenix minus 25. All other cards 0. The 56 cards sum to 100 points.
- The last seat gives the cards in its hand to the other team. The last seat gives its won tricks to the seat that finished first.
- Each team then scores the card points in its tricks.
- Double victory: the team scores 200 points and the other team 0. No card points count.
- The engine adds the points of each Tichu call.

## End of a match

- After a round is scored, the match ends when at least one team has reached the target points and the two totals differ.
- The team with the higher total wins.
- If both totals are equal, the teams play another round.
- The default target is 1,000 points.

## Edge cases

### Settled by the rules or the FAQ of the publisher

The engine follows each line.

1. Wish and bombs: a seat at turn must fulfil the wish even if the only legal combination with the wished card is a bomb. Rules: the wish must be fulfilled, "possibly in a bomb!".
2. Wish out of turn: the wish binds a seat only at its turn. A seat may play a bomb before its turn and need not fulfil the wish with it.
3. Wish on a lead: a seat that leads and holds the wished rank must lead a combination that contains it. Rules: the wish binds "the next player who has a card of the desired rank and can lawfully play it". This also holds for a combination that needs the Phoenix beside the wished card.
4. Dog: a bomb cannot be played on the Dog, and no bomb can be played while no trick is open. FAQ: "Das Ausspielrecht und der Hund können nicht gebombt werden."
5. Own trick: a seat may play a bomb on a trick that it is winning itself.
6. Dragon and the end of a round: if the last trick of a round is won with the Dragon, the winner still gives the trick to a seat of the other team.
7. Phoenix with 2 readings: the player names the rank, and the higher reading counts if the player names none. This holds for the full house of 2 pairs and for the straight with no gap. Before the check the engine gave the player no choice in the straight.
8. Tichu during the exchange: no call while some seats have given their cards and others have not. Before the check the engine accepted a call at any time in the exchange.
9. Both teams reach the target in the same round: the team with more points wins. Rules: "whoever have most points win".

### Not stated by the publisher: decided by Q on 2026-12-22

1. Equal totals at or above the target: the teams play another round. The rules only say that the team with more points wins.
2. Grand Tichu and Tichu: a seat that called Grand Tichu cannot also call Tichu.
3. Wish and the play of the Mah Jong: a card of the wished rank in the same play as the Mah Jong does not end the wish.
4. Tichu with 8 cards: the engine accepts a Tichu call only from a seat that holds 14 cards. The rules give each player the right to call "until he plays his first card", so a literal reading allows a Tichu call with 8 cards. A seat with 8 cards can call Grand Tichu only.
