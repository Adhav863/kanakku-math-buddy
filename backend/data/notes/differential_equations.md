# Differential Equations
Classes: 12-12

## Order and degree

A differential equation links a function to its derivatives. The order is the highest derivative in it, and the degree is the power of that derivative once the equation is a polynomial in derivatives. $\left(\frac{dy}{dx}\right)^2 + y = 0$ has order 1 and degree 2.

## Separating the variables

Put all the $y$ terms with $dy$ and all the $x$ terms with $dx$, then integrate both sides. $\frac{dy}{dx} = 2xy$ gives $\int \frac{dy}{y} = \int 2x\,dx$, so $\ln|y| = x^2 + C$ and $y = Ae^{x^2}$. This is how growth and decay are modelled.

## Linear differential equations

For $\frac{dy}{dx} + Py = Q$, where $P$ and $Q$ depend only on $x$, multiply by the integrating factor $e^{\int P\,dx}$. Then $y \cdot IF = \int Q \cdot IF\,dx + C$.
