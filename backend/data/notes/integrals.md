# Integrals
Classes: 12-12

## Integration as the reverse of differentiation

$\int f(x)\,dx = F(x) + C$ where $F' = f$. The constant $C$ is needed because constants vanish when you differentiate. $\int x^n dx = \frac{x^{n+1}}{n+1} + C$ for $n \neq -1$, $\int \frac{1}{x} dx = \ln|x| + C$, $\int \cos x\,dx = \sin x + C$, $\int e^x dx = e^x + C$.

## Substitution

Use it when the integral contains a function and its derivative. For $\int 2x\cos(x^2)\,dx$ put $u = x^2$, so $du = 2x\,dx$, giving $\int \cos u\,du = \sin(x^2) + C$. With limits, change them to values of $u$.

## Integration by parts

$\int u\,dv = uv - \int v\,du$. Choose $u$ by the order ILATE: inverse trig, log, algebraic, trig, exponential. $\int x e^x dx$ with $u = x$ gives $xe^x - e^x + C$.

## Definite integrals and area

$\int_a^b f(x)\,dx = F(b) - F(a)$. It gives the area between the curve and the x-axis, counting parts below the axis as negative. $\int_0^3 x^2 dx = \frac{27}{3} = 9$. To find a true area when the curve crosses the axis, split it there.
