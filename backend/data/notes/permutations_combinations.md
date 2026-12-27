# Permutations and Combinations
Classes: 11-12

## The counting principle and factorials

If one choice can be made in $m$ ways and then another in $n$ ways, together there are $m \times n$ ways. $n! = n(n-1)\cdots 1$ counts the ways to arrange $n$ different things, and $0! = 1$.

## Permutation or combination

If order matters use ${}^nP_r = \frac{n!}{(n-r)!}$. If it does not, use ${}^nC_r = \frac{n!}{r!(n-r)!}$. Choosing a captain and a vice-captain from 11 is $11 \times 10 = 110$. Choosing any 2 players is ${}^{11}C_2 = 55$.

## Binomial theorem

$(a + b)^n = \sum_{r=0}^{n} {}^nC_r\, a^{n-r} b^r$. The term numbered $r + 1$ is ${}^nC_r a^{n-r} b^r$. Example: the coefficient of $x^3$ in $(1 + x)^5$ is ${}^5C_3 = 10$.
