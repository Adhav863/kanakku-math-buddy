# Matrices and Determinants
Classes: 12-12

## Adding and multiplying matrices

Add matrices of the same size entry by entry. To multiply $AB$, columns of $A$ must equal rows of $B$; each entry is a row of $A$ times a column of $B$. Order matters: $AB$ and $BA$ are usually different.

## Determinant

$\begin{vmatrix} a & b \\ c & d \end{vmatrix} = ad - bc$. Expand a 3 by 3 along any row or column with signs $+ - +$, $- + -$, $+ - +$. If it is 0 the matrix is singular, which means it has no inverse.

## Inverse and solving equations

$A^{-1} = \frac{1}{|A|}\text{adj}\,A$, and for 2 by 2 it is $\frac{1}{ad - bc}\begin{pmatrix} d & -b \\ -c & a \end{pmatrix}$. Write simultaneous equations as $AX = B$; if $|A| \neq 0$ then $X = A^{-1}B$, and there is exactly one solution.
