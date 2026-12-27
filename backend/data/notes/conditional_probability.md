# Conditional Probability
Classes: 12-12

## Conditional probability and independence

$P(A|B) = \frac{P(A \cap B)}{P(B)}$ is the chance of $A$ once you know $B$ happened. Events are independent if $P(A \cap B) = P(A)P(B)$, meaning that knowing one tells you nothing about the other.

## Bayes' theorem

$P(A|B) = \frac{P(B|A)P(A)}{P(B)}$ turns the condition round. Example: box 1 has 3 red and 1 blue ball, box 2 has 1 red and 3 blue. A box is picked at random and the ball is red. The chance it was box 1 is $\frac{\frac{1}{2}\cdot\frac{3}{4}}{\frac{1}{2}\cdot\frac{3}{4} + \frac{1}{2}\cdot\frac{1}{4}} = \frac{3}{4}$.
