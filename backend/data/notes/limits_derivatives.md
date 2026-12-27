# Limits and Derivatives
Classes: 11-12

## What a limit is

$\lim_{x \to a} f(x)$ is the value $f(x)$ gets close to as $x$ gets close to $a$, even if $f(a)$ is not defined. It exists only if the left and right limits agree. $\frac{x^2-4}{x-2}$ is not defined at 2, but it equals $x + 2$ elsewhere, so its limit is 4. Useful limit: $\lim_{x \to 0} \frac{\sin x}{x} = 1$, with $x$ in radians.

## What a derivative is

The derivative is the rate of change, and the slope of the tangent: $f'(x) = \lim_{h \to 0} \frac{f(x+h) - f(x)}{h}$. If distance is $s(t)$, speed is $s'(t)$. For $x^2$ this gives $\lim (2x + h) = 2x$.

## Rules of differentiation

$\frac{d}{dx}x^n = nx^{n-1}$, $(\sin x)' = \cos x$, $(\cos x)' = -\sin x$, $(e^x)' = e^x$, $(\ln x)' = \frac{1}{x}$.

Product: $(uv)' = u'v + uv'$. Quotient: $\left(\frac{u}{v}\right)' = \frac{u'v - uv'}{v^2}$. Common mistake: the derivative of a product is not the product of the derivatives.

## Continuity

$f$ is continuous at $a$ if $\lim_{x \to a} f(x) = f(a)$: the limit exists, the value exists, and they are equal. A differentiable function is always continuous, but not the reverse: $|x|$ is continuous at 0 and has no derivative there, because of the corner.
