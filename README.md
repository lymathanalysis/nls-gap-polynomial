# Global polynomial verification for the two-dimensional NLS

This repository contains the computer-assisted part of the radial zero count in Section 5.4. The same two Chebyshev polynomials cover the whole parameter range $3 < p \le 256$ and the radial interval $0 \le s \le 3$. The proof uses the endpoint inequalities at $s=3$ to control the remaining half-line.

## Run the verification

Use Python 3.10 or later. The default check needs only the standard library.

```sh
cd reproduce_5_5
python verify_strip.py
```

The script reads [strip_coefficients.json](reproduce_5_5/strip_coefficients.json) next to [verify_strip.py](reproduce_5_5/verify_strip.py). A successful run exits with status zero and ends with

```text
PASS: one pair of polynomials on [0,3] for all 3 < p <= 256.
```

The displayed decimals are rounded for readability. The inequalities are checked with integers and rational numbers. The separate proof notes mentioned in the module docstring are optional. All data needed to run the check are in this repository.

## Recover the polynomials

From the same directory, run the following Python code to construct both polynomials in one call.

```python
import json
from pathlib import Path
from verify_strip import residual

data = json.loads(Path("strip_coefficients.json").read_text(encoding="ascii"))
A, C, P, G, q_tilde, U, D, R = residual(3, 256, data)
```

The radial coordinate is $X=2s/3-1$. The parameters $u,v$ in the code correspond to $\xi,\eta$ in the manuscript. Both range over $[-1,1]$. The function `parameters` maps them to $\theta=1/p$ and the strip between the two bounds on $\beta$.

Each JSON row `[i,j,[n0,...,nl]]` encodes the Chebyshev series

$$
2^{-58}T_i(u)T_j(v)\sum_{k=0}^l n_k T_k(X).
$$

The two arrays give the preliminary derivative coefficients. After the correction at the origin, $P'=sA$, $G'=sC$, $P(0)=0$ and $G(0)=1$. The polynomial $P$ approximates the normalized profile $w$ and $G$ approximates the comparison solution $F_\lambda$ with $\lambda=21/100$.

| Function | What it checks or computes |
| --- | --- |
| `residual` | Constructs the polynomials and the defects $D,R$ |
| `bounds3` | Encloses each polynomial over the full cube using Bernstein coefficients |
| `check_errors` | Checks the constants used to pass from residuals to solution errors |
| `endpoint_signs` | Checks the two parameter boundaries, the zero count conditions and the tail inequality |

## Optional coefficient search

With NumPy installed, `python verify_strip.py --refit` generates a fresh candidate and applies the same exact checks. It leaves the supplied coefficient file unchanged. For reproduction of the published numerical bounds, use the default command with the supplied coefficients.
